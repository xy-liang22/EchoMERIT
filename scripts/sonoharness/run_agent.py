"""SonoHarness Unified CLI: Project GT-Free Inputs, Run Pluggable Ablations, and Score Offline.

Actor (`run`) and Evaluator (`score`) are strictly separated:
- `run` installs `install_runtime_guard` blocking dataset answers, `structured-measurement.csv`, and SQLite,
  and receives ONLY projected GT-free actor inputs (`qa_id`, `study_handle`, `question`, `options`).
  Supports pluggable tool selection via `--tools-config <yaml/json>` or `--enabled-tools <names...>`.
- `score` reads offline ground-truth cohort JSONs and saved episodes independently.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cmd_project_actor_inputs(args: argparse.Namespace) -> None:
    """Offline projection: strip ALL ground truth fields from a cohort file to create an actor-safe input file."""
    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    items = cohort["items"]
    if args.per_category:
        by_cat: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for it in items:
            by_cat.setdefault(it["category"], {}).setdefault(it["task_id"], []).append(it)
        selected = []
        for cat in sorted(by_cat):
            tmap = by_cat[cat]
            tids = sorted(tmap.keys())
            picked: list[dict[str, Any]] = []
            idx = 0
            while len(picked) < args.per_category:
                added_any = False
                for tid in tids:
                    if idx < len(tmap[tid]):
                        picked.append(tmap[tid][idx])
                        added_any = True
                        if len(picked) >= args.per_category:
                            break
                if not added_any:
                    break
                idx += 1
            selected.extend(picked)
        items = selected
    elif args.limit:
        items = items[: args.limit]
    projected = []
    for it in items:
        row = {
            "qa_id": it["qa_id"],
            "study_handle": it.get("study_handle"),
            "question": it["question"],
            "options": it.get("options"),
        }
        if it.get("spatial_asset"):
            row["spatial_asset"] = it["spatial_asset"]
        if it.get("spatial_hint"):
            row["spatial_hint"] = it["spatial_hint"]
        projected.append(row)
    _write_json(args.out, {"schema_version": "sonoharness.v2.actor_inputs", "count": len(projected), "items": projected})
    print(f"Projected {len(projected)} GT-free actor inputs -> {args.out}")


def _build_stdio_bridge_planner(model_label: str) -> Any:
    """Minimal planner speaking the `__BRIDGE_REQ__:` stdio protocol with local `deepseek_bridge.py`."""

    class _StdioBridgePlanner:
        def __init__(self, label: str) -> None:
            self.metadata = {"backend": "stdio_bridge", "model": label}

        def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
            req = {"messages": messages, "tools": tools or []}
            sys.stdout.write("__BRIDGE_REQ__:" + json.dumps(req, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            line = sys.stdin.readline()
            if not line:
                raise RuntimeError("Stdio bridge closed unexpectedly")
            resp = json.loads(line)
            if resp.get("error"):
                raise RuntimeError(f"Bridge error ({resp.get('status')}): {resp['error']}")
            raw_msg = dict(resp.get("message") or {})
            # Normalize OpenAI tool_calls (`function: {name, arguments_json}`) -> SonoHarness internal format
            norm_calls = []
            for idx_c, tc in enumerate(raw_msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                cname = fn.get("name") or tc.get("name")
                raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                if cname:
                    norm_calls.append({"id": tc.get("id") or f"call_{turn}_{idx_c}", "name": cname, "arguments": parsed_args})
            out_msg: dict[str, Any] = {"role": "assistant", "content": raw_msg.get("content") or ""}
            if norm_calls:
                out_msg["tool_calls"] = norm_calls
            return out_msg, {"seconds": float(resp.get("seconds", 0.0)), "usage": resp.get("usage") or {}}

    return _StdioBridgePlanner(model_label)


def cmd_run(args: argparse.Namespace) -> None:
    """Run one or more ablation arms with strict GT runtime isolation and optional VERGE correction hook."""
    from sonoharness.core import LocalQwenPlanner, StudyCacheBackend, install_runtime_guard, run_episode
    from sonoharness.harness import build_correction_hook
    from sonoharness.memory import SonoMemory
    from sonoharness.tools import ToolContext, build_default_registry

    cfg = yaml.safe_load(args.paths.read_text(encoding="utf-8"))
    api_config = None
    if args.planner_mode == "api":
        from sonoharness.core.planner import APIConfig
        if args.api_config is None:
            raise ValueError("--planner-mode api requires --api-config")
        api_config = APIConfig.read(args.api_config)
        if not api_config.clinical_data_allowed:
            raise ValueError("API config must explicitly authorize the selected endpoint for clinical inputs")
    model_path = Path(cfg["models"]["text_audit_model"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    actor_doc = json.loads(args.actor_inputs.read_text(encoding="utf-8"))
    cases = actor_doc["items"]
    if args.limit:
        cases = cases[: args.limit]
    has_spatial = any(c.get("spatial_asset") for c in cases)

    # Load pluggable tool registry before installing read guard (if YAML path supplied)
    tool_cfg: Any = None
    if args.tools_config:
        tool_cfg = args.tools_config
    elif args.enabled_tools:
        tool_cfg = list(args.enabled_tools)
    registry = build_default_registry(tool_cfg)
    print(f"Active pluggable tools: {registry.names()}", file=sys.stderr, flush=True)

    # Strict GT runtime guard: block dataset roots, structured-measurement.csv, and SQLite
    allowed = [
        args.output_dir,
        args.actor_inputs,
        model_path,
        ROOT / "src",
        ROOT / "scripts/sonoharness",
        ROOT / "configs/sonoharness",
    ]
    if args.api_config:
        allowed.append(args.api_config)
    if args.bundle:
        allowed.append(args.bundle)
    if args.memory:
        allowed.append(args.memory)
    if args.adapter:
        allowed.append(args.adapter)
    for cp in (args.correction_cache or []):
        allowed.append(cp)
    for vp in (args.vlm_correction_cache or []):
        allowed.append(vp)
    if has_spatial:
        allowed.extend([
            Path(cfg["pretrained_root"]) / "a2",
            Path(cfg["cache_root"]) / "a2/wp37_vendor",
            *[Path(c["spatial_asset"]["path"]) for c in cases if c.get("spatial_asset")],
        ])
    forbidden = [
        cfg["data_root"],
        cfg["processed_root"],
        cfg["results_root"],
        cfg["cache_root"],
        *cfg["datasets"].values(),
    ]
    install_runtime_guard(forbidden_roots=forbidden, allowed_data_roots=allowed, writable_roots=[args.output_dir])

    # Sanity probe: prove GT isolation holds inside the actor process
    import sqlite3

    gt_blocked = {}
    for label, probe_path in {
        "structured_csv": Path(cfg["datasets"]["mimic_iv_echo"]) / "structured-measurement.csv",
        "dataset_tasks": Path(cfg["processed_root"]) / "a2/datasets/sonoechobench_v1/dataset_summary.json",
    }.items():
        try:
            probe_path.read_bytes()
            gt_blocked[label] = False
        except PermissionError:
            gt_blocked[label] = True
    try:
        sqlite3.connect(":memory:")
        gt_blocked["sqlite"] = False
    except PermissionError:
        gt_blocked["sqlite"] = True
    if not all(gt_blocked.values()):
        raise RuntimeError(f"Actor GT isolation check FAILED: {gt_blocked}")

    correction_hook = build_correction_hook(
        args.correction_mode,
        cache_paths=args.correction_cache or [],
        vlm_cache_paths=args.vlm_correction_cache or [],
        strict_gt_free=True,
    )
    _write_json(
        args.output_dir / "gt_guard.json",
        {
            "checks": gt_blocked,
            "enabled_tools": registry.names(),
            "correction_mode": args.correction_mode,
            "correction_hook": getattr(correction_hook, "name", "none"),
            "correction_records": getattr(correction_hook, "record_count", 0),
        },
    )

    backend = StudyCacheBackend(fast_bundle_path=args.bundle) if args.bundle and args.bundle.is_file() else None
    memory = SonoMemory.load(args.memory) if args.memory else None

    if args.planner_mode == "api":
        from sonoharness.core.planner import APIPlanner
        audit_dir = args.output_dir / "api_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        planner = APIPlanner(api_config, audit_dir)
    elif args.planner_mode == "stdio_bridge":
        print(f"Using stdio bridge planner (model={args.bridge_model_label})...", file=sys.stderr, flush=True)
        planner = _build_stdio_bridge_planner(args.bridge_model_label)
    else:
        print(f"Loading Qwen3-8B from {model_path} (adapter={args.adapter})...", file=sys.stderr, flush=True)
        planner = LocalQwenPlanner(model_path, max_tokens=args.max_tokens, adapter_path=args.adapter)

    ARM_CONFIGS = {
        "no_tools": {"tools_enabled": False, "harness_enabled": False, "memory_enabled": False},
        "base": {"tools_enabled": True, "harness_enabled": False, "memory_enabled": False},
        "harness": {"tools_enabled": True, "harness_enabled": True, "memory_enabled": False},
        "memory": {"tools_enabled": True, "harness_enabled": False, "memory_enabled": True, "memory_mode": "full"},
        "mem_cal_only": {"tools_enabled": True, "harness_enabled": False, "memory_enabled": True, "memory_mode": "cal_only"},
        "mem_playbook_only": {"tools_enabled": True, "harness_enabled": False, "memory_enabled": True, "memory_mode": "playbook_only"},
        "mem_llm_verifier": {"tools_enabled": True, "harness_enabled": False, "memory_enabled": True, "memory_mode": "full", "llm_verifier_enabled": True},
        "full": {"tools_enabled": True, "harness_enabled": True, "memory_enabled": True, "memory_mode": "full"},
    }

    for arm in args.arms:
        if arm not in ARM_CONFIGS:
            raise ValueError(f"Unknown arm: {arm}")
        acfg = ARM_CONFIGS[arm]
        if acfg["memory_enabled"] and memory is None:
            raise ValueError(f"Arm '{arm}' requires --memory")
        arm_dir = args.output_dir / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        t_arm = time.perf_counter()
        print(f"\n=== Running Arm: {arm} ({len(cases)} cases, correction={args.correction_mode}) ===", file=sys.stderr, flush=True)
        for i, case in enumerate(cases, 1):
            ep_path = arm_dir / f"{case['qa_id']}.json"
            if args.resume and ep_path.is_file():
                continue
            sp_assets = {"primary": case["spatial_asset"]} if case.get("spatial_asset") else {}
            mem_mode = acfg.get("memory_mode", "full")
            ctx = ToolContext(
                study_id=case.get("study_handle"),
                backend=backend,
                memory=memory if (acfg["memory_enabled"] and mem_mode in {"full", "cal_only"}) else None,
                spatial_assets=sp_assets,
                specialist_cfg=cfg if sp_assets else None,
                output_dir=(arm_dir / "artifacts" / case["qa_id"]) if sp_assets else None,
            )
            ep = run_episode(
                episode_id=f"{arm}:{case['qa_id']}",
                question=case["question"],
                options=case.get("options"),
                spatial_hint=case.get("spatial_hint"),
                planner=planner,
                registry=registry,
                ctx=ctx,
                memory=memory,
                correction_hook=correction_hook if acfg["harness_enabled"] else None,
                tools_enabled=acfg["tools_enabled"],
                harness_enabled=acfg["harness_enabled"],
                memory_enabled=acfg["memory_enabled"],
                memory_mode=mem_mode,
                llm_verifier_enabled=bool(acfg.get("llm_verifier_enabled", False)),
                max_turns=args.max_turns,
                max_tool_calls=args.max_tool_calls,
            )
            _write_json(ep_path, ep)
            if i % 15 == 0 or i == len(cases):
                elapsed = time.perf_counter() - t_arm
                print(
                    f"  [{arm}] {i}/{len(cases)} | elapsed={elapsed:.1f}s ({elapsed/i:.2f}s/case) "
                    f"| last={ep['final'].get('decision')}/{ep['final'].get('choice') or ep['final'].get('numeric_value')} "
                    f"| calls={ep['metrics']['tool_calls']} | corr={ep['harness_stats'].get('corrections_applied', 0)}",
                    file=sys.stderr,
                    flush=True,
                )
        print(f"Finished Arm '{arm}' in {time.perf_counter()-t_arm:.1f}s", file=sys.stderr, flush=True)


def cmd_score(args: argparse.Namespace) -> None:
    """Offline independent evaluation across all arms + paired flip matrix comparison."""
    from sonoharness.eval import aggregate_evaluations, evaluate_episode, flip_matrix
    from sonoharness.eval.scorer import make_missing_episode_eval

    cohort = json.loads(args.cohort.read_text(encoding="utf-8"))
    ref_map = {it["qa_id"]: it for it in cohort["items"]}

    arm_evals: dict[str, list[dict[str, Any]]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}

    for arm in args.arms:
        arm_dir = args.run_dir / arm
        if not arm_dir.is_dir():
            print(f"Skipping missing arm dir: {arm_dir}")
            continue
        rows = []
        n_missing = 0
        for qid in sorted(ref_map.keys()):
            ep_file = arm_dir / f"{qid}.json"
            if not ep_file.is_file():
                n_missing += 1
                rows.append(make_missing_episode_eval(ref_map[qid]))
                continue
            ep = json.loads(ep_file.read_text(encoding="utf-8"))
            rows.append(evaluate_episode(ep, ref_map[qid]))
        if n_missing > 0:
            print(f"WARNING: Arm '{arm}' is missing {n_missing}/{len(ref_map)} episode files (scored as strict_correct=False).")
            if getattr(args, "strict_complete", False):
                raise RuntimeError(f"Arm '{arm}' missing {n_missing}/{len(ref_map)} episode files under --strict-complete")
        arm_evals[arm] = rows
        arm_summaries[arm] = aggregate_evaluations(rows)
        _write_json(args.run_dir / f"eval_{arm}.json", {"arm": arm, "n_expected": len(ref_map), "n_missing": n_missing, "summary": arm_summaries[arm], "per_case": rows})

    comparisons = {}
    pairs = [("base", "harness"), ("base", "memory"), ("base", "full"), ("harness", "full"), ("memory", "full"), ("no_tools", "base"), ("no_tools", "full")]
    for a, b in pairs:
        if a in arm_evals and b in arm_evals:
            comparisons[f"{a}_vs_{b}"] = flip_matrix(arm_evals[a], arm_evals[b], metric_key="correct")
            comparisons[f"{a}_vs_{b}_strict"] = flip_matrix(arm_evals[a], arm_evals[b], metric_key="strict_correct")

    report = {
        "run_dir": str(args.run_dir),
        "cohort": str(args.cohort),
        "arms": arm_summaries,
        "comparisons": comparisons,
    }
    _write_json(args.run_dir / "ablation_summary.json", report)

    print("\n================ ABLATION SUMMARY (AGGREGATE) ================")
    header = f"{'Arm':10s} | {'N':>4s} | {'Acc':>6s} | {'Strict':>6s} | {'Ground':>6s} | {'Soft':>6s} | {'GRPO_R':>6s} | {'Calls':>5s} | {'Inv':>4s} | {'Wall':>5s}"
    print(header)
    print("-" * len(header))
    for arm in args.arms:
        if arm not in arm_summaries:
            continue
        o = arm_summaries[arm]["overall"]
        print(
            f"{arm:10s} | {o['n']:4d} | {o['accuracy']*100:5.1f}% | {o['strict_accuracy']*100:5.1f}% | "
            f"{o['grounded_rate']*100:5.1f}% | {o['mean_soft_score']:6.3f} | {o['mean_grpo_reward']:6.3f} | "
            f"{o['mean_tool_calls']:5.2f} | {o['mean_invalid_calls']:4.2f} | {o['mean_wall_s']:4.1f}s"
        )

    print("\n--- Accuracy by Category ---")
    cats = sorted({c for s in arm_summaries.values() for c in s.get("by_category", {})})
    cat_hdr = f"{'Category':24s} | " + " | ".join(f"{a:>8s}" for a in args.arms if a in arm_summaries)
    print(cat_hdr)
    print("-" * len(cat_hdr))
    for c in cats:
        vals = []
        for a in args.arms:
            if a in arm_summaries:
                bc = arm_summaries[a]["by_category"].get(c)
                vals.append(f"{bc['accuracy']*100:6.1f}%" if bc else "   --  ")
        print(f"{c:24s} | " + " | ".join(f"{v:>8s}" for v in vals))

    print("\n--- Accuracy by Format & Seen/Unseen ---")
    for label, field in (("Format", "by_format"), ("Split", "by_seen_unseen")):
        keys = sorted({k for s in arm_summaries.values() for k in s.get(field, {})})
        for k in keys:
            vals = []
            for a in args.arms:
                if a in arm_summaries:
                    bk = arm_summaries[a].get(field, {}).get(k)
                    vals.append(f"{bk['accuracy']*100:5.1f}% ({bk['n']})" if bk else "    --     ")
            print(f"  [{label:6s}] {k:18s} | " + " | ".join(f"{v:>12s}" for v in vals))

    print("\n--- Paired Flip Matrix (Wrong->Right vs Right->Wrong) ---")
    for k, fm in comparisons.items():
        if not k.endswith("_strict"):
            print(f"  {k:20s}: {fm['base_acc']*100:5.1f}% -> {fm['new_acc']*100:5.1f}% ({fm['delta_pp']:+5.1f}pp) | W->R={fm['wrong_to_right']:3d}, R->W={fm['right_to_wrong']:3d}, net={fm['net_gain']:+3d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_proj = sub.add_parser("project")
    p_proj.add_argument("--cohort", type=Path, required=True)
    p_proj.add_argument("--out", type=Path, required=True)
    p_proj.add_argument("--limit", type=int)
    p_proj.add_argument("--per-category", type=int)

    p_run = sub.add_parser("run")
    p_run.add_argument("--paths", type=Path, required=True)
    p_run.add_argument("--actor-inputs", type=Path, required=True)
    p_run.add_argument("--bundle", type=Path, default=None)
    p_run.add_argument("--memory", type=Path)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--arms", nargs="+", default=["base", "harness", "memory", "full"])
    p_run.add_argument("--tools-config", type=Path, help="Optional YAML/JSON pluggable tool configuration file.")
    p_run.add_argument("--enabled-tools", nargs="+", help="Optional explicit list of enabled tool names.")
    p_run.add_argument("--adapter", type=Path)
    p_run.add_argument(
        "--correction-mode",
        default="none",
        choices=["none", "m0", "m2", "m2_dist", "m2_sign4", "vlm", "hybrid_vlm"],
        help="Optional pluggable VERGE correction hook mode.",
    )
    p_run.add_argument("--correction-cache", type=Path, nargs="*", default=[], help="Actor-safe VERGE JSONL cache path(s).")
    p_run.add_argument("--vlm-correction-cache", type=Path, nargs="*", default=[], help="Optional VLM diagnosis JSONL cache for hybrid_vlm.")
    p_run.add_argument("--planner-mode", default="local", choices=["local", "api", "stdio_bridge"])
    p_run.add_argument("--api-config", type=Path, help="Explicitly authorized self-hosted endpoint configuration.")
    p_run.add_argument("--bridge-model-label", default="self-hosted-planner")
    p_run.add_argument("--max-turns", type=int, default=8)
    p_run.add_argument("--max-tool-calls", type=int, default=12)
    p_run.add_argument("--max-tokens", type=int, default=768)
    p_run.add_argument("--limit", type=int)
    p_run.add_argument("--resume", action="store_true")

    p_score = sub.add_parser("score")
    p_score.add_argument("--cohort", type=Path, required=True)
    p_score.add_argument("--run-dir", type=Path, required=True)
    p_score.add_argument("--arms", nargs="+", default=["no_tools", "base", "harness", "memory", "full"])
    p_score.add_argument("--strict-complete", action="store_true", help="Fail immediately if any cohort episode JSON is missing.")

    args = parser.parse_args()
    os.umask(0o077)
    {"project": cmd_project_actor_inputs, "run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
