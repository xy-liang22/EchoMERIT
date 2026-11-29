#!/usr/bin/env python3
"""Step 2: Multi-Turn Harness-Guided GRPO Trainer for SonoHarness.

Warm-starts from the winning Step 1B LoRA SFT adapter and optimizes multi-turn
tool-calling + evidence synthesis directly with independent Evaluator + Verification
Harness rewards (`compute_harness_grpo_reward`), using:
  1. Single-backbone dual-adapter PEFT (`"default"` trainable policy vs `"ref"` frozen
     SFT reference adapter — Schulman k3 Monte Carlo KL estimator vs pi_SFT in ~170 MB).
  2. Strict Train-only sampling, strictly excluding the 6 Study + 2 Text held-out unseen tasks.
  3. 5-Fold Out-of-Fold Train Memory (mapped by parent patient fold for BOTH Study and Single-Video)
     + 80%/20% Memory Dropout (zero in-sample optimism).
  4. Exact multi-turn assistant-only token masking (0 gradient on system/user/tool observations) with
     deterministic no-dropout log-prob evaluation (`lp_old == lp_new` before step 1) and multi-epoch
     PPO/DAPO Clip-Higher updates (`--ppo-epochs 2`).
  5. Built-in reward-hacking audit (`high_reward_wrong` counter) & resumable checkpointing.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sonoharness.core import StudyCacheBackend, run_episode
from sonoharness.core.planner import parse_hermes, qwen_messages
from sonoharness.eval.scorer import ALL_HELD_OUT_TASKS, evaluate_episode
from sonoharness.harness import (
    compute_harness_grpo_group_rewards_v3_cf,
    compute_harness_grpo_reward_v2,
    compute_harness_grpo_reward_v3,
)
from sonoharness.memory.store import SonoMemory
from sonoharness.tools import ToolContext, build_default_registry


def stable_fold(study_handle: str, num_folds: int = 5) -> int:
    digest = hashlib.sha256(study_handle.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % num_folds


def compute_group_advantages(
    rewards: list[float],
    eps: float = 1e-4,
    *,
    adv_mode: str = "std",
    min_spread: float = 0.15,
    accs: list[int] | None = None,
    paw_zero: bool = False,
    mixed_only: bool = False,
) -> tuple[list[float], bool]:
    """Return group-relative GRPO advantages and whether the group carries usable signal.

    - `adv_mode == "std"`: classic GRPO `(r - mean) / (std + eps)`.
    - `adv_mode == "dr_grpo"`: Dr. GRPO unnormalized centered advantage `r - mean` (removes std
      amplification bias on noisy low-variance groups) + DAPO dynamic spread gate (`max-min >= min_spread`).
    - `paw_zero=True`: enforces **Positive-Advantage-Wrong = 0 (PAW=0)** — skips all-wrong groups
      (`sum(accs) == 0`) and clamps `adv_i <= 0.0` for every wrong rollout (`accs[i] == 0`), so no
      wrong clinical answer can ever receive a positive policy gradient.
    - `mixed_only=True`: DAPO dynamic outcome filter — requires `0 < sum(accs) < len(accs)` so 100%
      of gradient updates contrast strictly correct vs wrong rollouts (neither all-wrong nor all-right).
    """
    if not rewards:
        return [], False
    if accs is not None and len(accs) == len(rewards):
        n_ok = sum(1 for a in accs if a)
        if paw_zero and n_ok == 0:
            return [0.0 for _ in rewards], False
        if mixed_only and (n_ok == 0 or n_ok == len(accs)):
            return [0.0 for _ in rewards], False
    mean_r = sum(rewards) / len(rewards)
    if adv_mode == "dr_grpo":
        spread = max(rewards) - min(rewards)
        if spread < min_spread:
            return [0.0 for _ in rewards], False
        advs = [r - mean_r for r in rewards]
    else:
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        if std_r < eps:
            return [0.0 for _ in rewards], False
        advs = [(r - mean_r) / (std_r + eps) for r in rewards]
    if paw_zero and accs is not None and len(accs) == len(advs):
        advs = [min(a, 0.0) if not ok else a for a, ok in zip(advs, accs)]
        if max((abs(a) for a in advs), default=0.0) < 1e-6:
            return [0.0 for _ in rewards], False
    return advs, True


def build_assistant_token_mask(
    input_ids: list[int],
    *,
    im_start_id: int,
    im_end_id: int,
    assistant_role_ids: list[int],
    think_end_id: int | None = None,
    newline_ids: set[int] | None = None,
    tool_turn_weight: float = 1.0,
) -> list[float]:
    """Build exact mask selecting ONLY assistant-generated tokens across multi-turn Qwen3 IDs.

    Inside each `<|im_start|>assistant\\n[<think>\\n\\n</think>\\n\\n]<COMPLETION><|im_end|>` block,
    marks `<COMPLETION><|im_end|>` as active (`tool_turn_weight` for earlier tool-calling turns,
    `1.0` for the final synthesis/decision turn) and leaves system, user, and `<tool_response>` as 0.0.
    """
    n = len(input_ids)
    spans: list[tuple[int, int]] = []
    role_len = len(assistant_role_ids)
    nl_set = newline_ids or set()
    i = 0
    while i < n:
        if input_ids[i] == im_start_id and i + 1 + role_len <= n:
            if input_ids[i + 1 : i + 1 + role_len] == assistant_role_ids:
                # Locate matching <|im_end|>
                end = i + 1 + role_len
                while end < n and input_ids[end] != im_end_id:
                    end += 1
                start = i + 1 + role_len
                # Skip optional leading empty <think>\n\n</think>\n\n prefix emitted by Qwen3 template
                if think_end_id is not None:
                    for pos in range(start, min(end, start + 12)):
                        if input_ids[pos] == think_end_id:
                            start = pos + 1
                            while start < end and input_ids[start] in nl_set:
                                start += 1
                            break
                stop_incl = min(end + 1, n)
                spans.append((start, stop_incl))
                i = stop_incl
                continue
        i += 1

    mask: list[float] = [0.0] * n
    for span_idx, (start, stop_incl) in enumerate(spans):
        w = 1.0 if span_idx == len(spans) - 1 else float(tool_turn_weight)
        for pos in range(start, stop_incl):
            mask[pos] = w
    return mask


def encode_episode_for_grpo(
    episode: dict[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 4096,
    tool_turn_weight: float = 1.0,
) -> tuple[list[int], list[float]] | None:
    """Render a completed multi-turn episode into (input_ids, assistant_weights) for GRPO loss."""
    messages = episode.get("messages") or []
    tools = episode.get("tool_schemas") or []
    if len(messages) < 3:
        return None

    wire = qwen_messages(messages)
    full_text = tokenizer.apply_chat_template(
        wire,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    input_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    if not input_ids or len(input_ids) > max_seq_len:
        return None

    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    if think_end_id == tokenizer.unk_token_id:
        think_end_id = None
    assistant_role_ids = tokenizer("assistant\n", add_special_tokens=False).input_ids
    newline_ids = set(tokenizer("\n", add_special_tokens=False).input_ids) | set(
        tokenizer("\n\n", add_special_tokens=False).input_ids
    )
    mask = build_assistant_token_mask(
        input_ids,
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        assistant_role_ids=assistant_role_ids,
        think_end_id=think_end_id,
        newline_ids=newline_ids,
        tool_turn_weight=tool_turn_weight,
    )
    if sum(mask) <= 0.0:
        return None
    return input_ids, mask


class SamplingPeftPlanner:
    """Wraps a live PEFT Qwen3-8B model for stochastic on-policy multi-turn rollouts."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_tokens: int = 512,
        max_prompt_tokens: int = 4608,
        temperature: float = 0.75,
        top_p: float = 0.92,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.max_prompt_tokens = max(3800, int(max_prompt_tokens))
        self.temperature = temperature
        self.top_p = top_p
        self.metadata = {"backend": "qwen3-8b-grpo-onpolicy", "protocol": "qwen_hermes"}

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        turn: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        import torch

        wire = qwen_messages(messages)
        text = self.tokenizer.apply_chat_template(
            wire,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        if inputs["input_ids"].shape[1] > self.max_prompt_tokens:
            raise ValueError(f"Context ({inputs['input_ids'].shape[1]}) exceeds GRPO rollout token budget ({self.max_prompt_tokens})")
        t0 = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        count = int(output.shape[1] - inputs["input_ids"].shape[1])
        cost = {
            "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]), "completion_tokens": count},
            "seconds": time.monotonic() - t0,
        }
        if count >= self.max_tokens:
            raise ValueError("Completion truncated at GRPO generation budget")
        message = parse_hermes(raw, turn)
        message.setdefault("reasoning_content", "")
        return message, cost


def load_grpo_train_prompts(
    dataset_root: Path,
    *,
    include_text: bool,
    study_limit: int,
    sv_limit: int,
    text_limit: int,
    hard_only: bool = False,
    curriculum_easy_to_hard: bool = False,
    sv_cohort: Path | None = None,
    text_cohort: Path | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build strictly Train-only, Seen-tasks-only GRPO prompt pool prioritized toward high-variance tasks."""
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []

    # High-value categories where policy optimization yields largest real gains
    study_priority_cats = (
        {"composite_reasoning", "guideline_reasoning", "derived_formula", "severity_grading"}
        if hard_only
        else {
            "composite_reasoning",
            "guideline_reasoning",
            "severity_grading",
            "derived_formula",
            "binary_finding",
            "direct_measurement",
        }
    )

    def _sample_balanced(items: list[dict[str, Any]], limit: int, modality: str, extra_weight_cats: set[str] | None = None) -> list[dict[str, Any]]:
        eligible = [
            it for it in items
            if it.get("split") == "train" and it.get("task_id") not in ALL_HELD_OUT_TASKS
        ]
        by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for it in eligible:
            by_cat[it.get("category", "other")].append(it)
        for v in by_cat.values():
            rng.shuffle(v)
        chosen: list[dict[str, Any]] = []
        cats = sorted(by_cat.keys())
        # Give composite_reasoning / hard multi-step categories 2x sampling slots
        slots: list[str] = []
        for c in cats:
            slots.append(c)
            if extra_weight_cats and c in extra_weight_cats:
                slots.append(c)
        idx = 0
        while len(chosen) < limit and slots:
            c = slots[idx % len(slots)]
            if by_cat[c]:
                row = dict(by_cat[c].pop())
                row["_grpo_modality"] = modality
                chosen.append(row)
                idx += 1
            else:
                slots = [s for s in slots if s != c]
        return chosen

    study_pool = json.loads((dataset_root / "cohorts/train_pool_v1.json").read_text(encoding="utf-8"))["items"]
    study_pool = [it for it in study_pool if it.get("category") in study_priority_cats]
    prompts.extend(
        _sample_balanced(
            study_pool,
            study_limit,
            "study",
            extra_weight_cats={"composite_reasoning", "severity_grading", "guideline_reasoning", "derived_formula"},
        )
    )

    if sv_cohort is not None:
        sv_path = sv_cohort
    else:
        v2_sv = dataset_root / "single_video_v2/cohorts/sv_train_v2.json"
        sv_path = v2_sv if v2_sv.is_file() else (dataset_root / "single_video/cohorts/sv_train_v1.json")
    if sv_path.is_file() and sv_limit > 0:
        sv_pool = json.loads(sv_path.read_text(encoding="utf-8"))["items"]
        prompts.extend(_sample_balanced(sv_pool, sv_limit, "single_video", extra_weight_cats={"composite_reasoning", "guideline_reasoning", "severity_grading"}))

    if include_text and text_limit > 0:
        if text_cohort is not None:
            txt_path = text_cohort
        else:
            v2_txt = dataset_root / "text_reasoning_v2/cohorts/text_train_v2.json"
            txt_path = v2_txt if v2_txt.is_file() else (dataset_root / "text_reasoning/cohorts/text_train_v1.json")
        if txt_path.is_file():
            txt_pool = json.loads(txt_path.read_text(encoding="utf-8"))["items"]
            prompts.extend(_sample_balanced(txt_pool, text_limit, "text", extra_weight_cats={"text_clinical_algorithm", "text_clinical_triage"}))

    # Final ironclad isolation assert
    for p in prompts:
        assert p.get("split") == "train", f"NON-TRAIN LEAKAGE: {p.get('qa_id')}"
        assert p.get("task_id") not in ALL_HELD_OUT_TASKS, f"UNSEEN TASK LEAKAGE: {p.get('task_id')}"

    if curriculum_easy_to_hard:
        # 3-stage clinical complexity curriculum (strictly Train-only):
        # Stage 1: single-head / binary / abstention -> Stage 2: formula & guideline -> Stage 3: severity & composite
        tier_map = {
            "abstention_unsupported": 0,
            "direct_measurement": 0,
            "binary_finding": 0,
            "derived_formula": 1,
            "guideline_reasoning": 1,
            "severity_grading": 2,
            "composite_reasoning": 2,
        }
        tiers: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
        for p in prompts:
            tiers[tier_map.get(str(p.get("category") or ""), 2)].append(p)
        ordered: list[dict[str, Any]] = []
        for t in (0, 1, 2):
            rng.shuffle(tiers[t])
            ordered.extend(tiers[t])
        return ordered

    rng.shuffle(prompts)
    return prompts


def _set_dropout_eval(model: Any) -> int:
    """Keep gradient checkpointing enabled (model.train()) while freezing all Dropout modules
    (including PEFT lora_dropout) in eval mode so lp_old and lp_new share identical deterministic
    forward semantics with ZERO dropout-induced importance-ratio noise."""
    import torch.nn as nn

    n_disabled = 0
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.eval()
            n_disabled += 1
    return n_disabled


def _token_logprobs(model: Any, input_ids_t: Any, *, with_grad: bool) -> Any:
    """Compute per-token log-probabilities log p(x_t | x_<t) for positions 1..T-1."""
    import torch
    import torch.nn.functional as F

    ctx_mgr = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx_mgr:
        logits = model(input_ids=input_ids_t, use_cache=False).logits  # [1, T, V]
        shift_logits = logits[:, :-1, :].float()
        shift_labels = input_ids_t[:, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # [1, T-1]
        return token_lp.squeeze(0)  # [T-1]


def train_grpo(args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "grpo_train_log.jsonl"

    prompts = load_grpo_train_prompts(
        args.dataset_root,
        include_text=args.include_text,
        study_limit=args.study_limit,
        sv_limit=args.sv_limit,
        text_limit=args.text_limit,
        hard_only=bool(getattr(args, "hard_only", False)),
        curriculum_easy_to_hard=bool(getattr(args, "curriculum_easy_to_hard", False)),
        sv_cohort=getattr(args, "sv_cohort", None),
        text_cohort=getattr(args, "text_cohort", None),
        seed=args.seed,
    )
    print(
        f"Loaded {len(prompts)} Train-only Seen-only GRPO prompts "
        f"(include_text={args.include_text}, reward_mode={args.reward_mode}, hard_only={getattr(args, 'hard_only', False)}, "
        f"curriculum={getattr(args, 'curriculum_easy_to_hard', False)}, paw_zero={getattr(args, 'paw_zero', False)}, "
        f"mixed_only={getattr(args, 'mixed_only', False)}, replay_mixed={getattr(args, 'replay_mixed', False)})",
        flush=True,
    )

    from sonoharness.harness import build_correction_hook

    study_backend = StudyCacheBackend(fast_bundle_path=args.study_bundle)
    sv_backend = StudyCacheBackend(fast_bundle_path=args.sv_bundle) if args.sv_bundle and args.sv_bundle.is_file() else None
    full_memory = SonoMemory.load(args.memory)
    if (args.oof_dir / "study_to_fold.json").is_file():
        study_to_fold: dict[str, int] = json.loads((args.oof_dir / "study_to_fold.json").read_text(encoding="utf-8"))
    elif (args.oof_dir / "oof_manifest.json").is_file():
        study_to_fold = json.loads((args.oof_dir / "oof_manifest.json").read_text(encoding="utf-8")).get("study_to_fold", {})
    else:
        study_to_fold = {}
    oof_memories = {
        k: SonoMemory.load(args.oof_dir / f"memory_oof_fold{k}.json")
        for k in range(5)
    }
    corr_hook = build_correction_hook(
        getattr(args, "correction_mode", "none"),
        cache_paths=getattr(args, "correction_cache", []) or [],
        strict_gt_free=True,
    )
    print(f"GRPO correction hook: {getattr(corr_hook, 'name', 'none')} (records={getattr(corr_hook, 'record_count', 0)}, oof_studies={len(study_to_fold)})", flush=True)
    registry = build_default_registry()

    print(f"Loading Qwen3-8B + dual PEFT adapters ('default' trainable + 'ref' frozen) from {args.sft_adapter}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda()
    base_model.config.use_cache = False

    # Load trainable policy adapter ("default") and frozen SFT reference adapter ("ref") on ONE 8B backbone
    model = PeftModel.from_pretrained(base_model, str(args.sft_adapter), adapter_name="default", is_trainable=True)
    model.load_adapter(str(args.sft_adapter), adapter_name="ref", is_trainable=False)
    for name, p in model.named_parameters():
        if ".ref." in name:
            p.requires_grad_(False)
    model.set_adapter("default")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable LoRA params: {sum(p.numel() for p in trainable_params):,}", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_steps = min(args.max_steps, len(prompts))
    ppo_epochs = max(1, int(args.ppo_epochs))
    target_updates = int(getattr(args, "target_updates", 0) or 0)
    expected_opt_steps = (
        int(args.expected_updates)
        if getattr(args, "expected_updates", 0) > 0
        else (
            target_updates * ppo_epochs
            if target_updates > 0
            else max(20, int(round(total_steps * 0.40)) * ppo_epochs)
        )
    )
    warmup_steps = max(3, min(10, expected_opt_steps // 10))
    if getattr(args, "lr_schedule", "cosine") == "constant_warmup":
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)
    else:
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(warmup_steps + 1, expected_opt_steps),
        )

    planner = SamplingPeftPlanner(
        model,
        tokenizer,
        max_tokens=args.max_new_tokens,
        max_prompt_tokens=max(3800, args.max_seq_len - args.max_new_tokens),
        temperature=args.temperature,
        top_p=args.top_p,
    )

    t0 = time.perf_counter()
    rolling_rewards: list[float] = []
    rolling_accs: list[float] = []
    rolling_kls: list[float] = []
    skipped_zero_var = 0
    skipped_all_wrong = 0
    skipped_all_right = 0
    mixed_updates = 0
    paw_violations = 0
    replayed_prompts = 0
    dropped_overlong = 0
    high_reward_wrong_total = 0
    updates_done = 0
    opt_steps_done = 0
    sv_oof_matched = 0
    sv_oof_fallback = 0
    total_clip_low = 0
    total_clip_high = 0
    total_ratio_toks = 0

    paw_zero = bool(getattr(args, "paw_zero", False))
    mixed_only = bool(getattr(args, "mixed_only", False))
    replay_mixed = bool(getattr(args, "replay_mixed", False))
    save_every_updates = int(getattr(args, "save_every_updates", 0) or 0)
    prompt_queue: list[dict[str, Any]] = list(prompts[:total_steps])
    replay_buffer: list[dict[str, Any]] = []

    step_idx = 0
    while (prompt_queue or replay_buffer) and step_idx < args.max_steps:
        if target_updates > 0 and updates_done >= target_updates:
            break
        # Interleave deferred learnable-frontier replays after every 6 primary prompts (or when primary empties)
        if replay_buffer and (not prompt_queue or (step_idx > 0 and step_idx % 6 == 0)):
            case = replay_buffer.pop(0)
            replayed_prompts += 1
        else:
            case = prompt_queue.pop(0)
        modality = case["_grpo_modality"]
        sh = case.get("study_handle")

        # 5-Fold Out-of-Fold Memory + 80%/20% Memory Dropout (using parent_study_handle for SV!)
        use_mem = rng.random() < 0.80
        if modality == "text":
            active_mem = full_memory if use_mem else None
            backend = None
        else:
            backend = sv_backend if modality == "single_video" else study_backend
            parent_sh = case.get("parent_study_handle")
            if not parent_sh and modality == "single_video" and backend and backend.fast_bundle:
                parent_sh = ((backend.fast_bundle["studies"].get(sh) or {}).get("inventory") or {}).get("parent_study_handle")
            fold_id = None
            for cand_k in (parent_sh, sh):
                if cand_k and cand_k in study_to_fold:
                    fold_id = study_to_fold[cand_k]
                    break
            if fold_id is None:
                if modality == "single_video":
                    sv_oof_fallback += 1
                if study_to_fold and not getattr(args, "allow_oof_hash_fallback", False):
                    raise KeyError(
                        f"Missing OOF patient fold for modality={modality} sh={sh!r} parent_sh={parent_sh!r}; "
                        "rebuild OOF memories with parent-patient SV mapping."
                    )
                fold_id = stable_fold(parent_sh or sh) if (parent_sh or sh) else 0
            elif modality == "single_video":
                sv_oof_matched += 1
            active_mem = oof_memories[fold_id] if (use_mem and sh) else None

        # 1. On-policy rollout generation (G episodes per prompt) with KV cache ENABLED for 4x speed
        model.eval()
        model.set_adapter("default")
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        base_model.config.use_cache = True

        rollouts: list[dict[str, Any]] = []
        rewards: list[float] = []
        accs: list[int] = []
        for g in range(args.group_size):
            ctx = ToolContext(study_id=sh if modality != "text" else None, backend=backend, memory=active_mem)
            ep = run_episode(
                episode_id=f"grpo_s{step_idx}_g{g}:{case['qa_id']}",
                question=case["question"],
                options=case.get("options"),
                spatial_hint=case.get("spatial_hint"),
                planner=planner,
                registry=registry,
                ctx=ctx,
                memory=active_mem,
                correction_hook=corr_hook if modality != "text" else None,
                tools_enabled=True,
                harness_enabled=True,
                memory_enabled=active_mem is not None,
                max_turns=args.max_turns,
                max_tool_calls=args.max_tool_calls,
            )
            ev = evaluate_episode(ep, case)
            if args.reward_mode == "outcome_only":
                rew = 1.0 if ev.get("strict_correct", ev["correct"]) else 0.0
            elif args.reward_mode == "harness_v2":
                rew = float(compute_harness_grpo_reward_v2(ep, ev)["total_reward"])
            elif args.reward_mode == "harness_v3":
                rew = float(compute_harness_grpo_reward_v3(ep, ev)["total_reward"])
            elif args.reward_mode in ("harness_v3_cf", "harness_v3_nocf"):
                rew = 0.0  # populated cleanly across the full group right after rollout loop
            else:
                rew = float(ev["grpo_reward"]["total_reward"])
            if args.reward_mode not in ("harness_v3_cf", "harness_v3_nocf") and (not ev.get("strict_correct", ev["correct"])) and rew >= 0.5:
                high_reward_wrong_total += 1
            encoded = encode_episode_for_grpo(
                ep,
                tokenizer,
                max_seq_len=args.max_seq_len,
                tool_turn_weight=args.tool_turn_weight,
            )
            if encoded is None:
                dropped_overlong += 1
            rollouts.append({"episode": ep, "eval": ev, "reward": rew, "encoded": encoded})
            rewards.append(rew)
            accs.append(1 if ev.get("strict_correct", ev["correct"]) else 0)

        if args.reward_mode in ("harness_v3_cf", "harness_v3_nocf"):
            grp_rews = compute_harness_grpo_group_rewards_v3_cf(
                [(r["episode"], r["eval"]) for r in rollouts],
                enable_cf_rescue=(args.reward_mode == "harness_v3_cf"),
            )
            rewards = []
            for r_obj, g_dict in zip(rollouts, grp_rews):
                rv = float(g_dict["total_reward"])
                r_obj["reward"] = rv
                rewards.append(rv)
                if (not r_obj["eval"].get("strict_correct", r_obj["eval"]["correct"])) and rv >= 0.5:
                    high_reward_wrong_total += 1

        rolling_rewards.append(sum(rewards) / len(rewards))
        rolling_accs.append(sum(accs) / len(accs))

        n_ok = sum(accs)
        is_mixed_group = 0 < n_ok < len(accs)
        advantages, has_signal = compute_group_advantages(
            rewards,
            adv_mode=args.adv_mode,
            min_spread=args.min_reward_spread,
            accs=accs,
            paw_zero=paw_zero,
            mixed_only=mixed_only,
        )
        if not has_signal:
            if n_ok == 0:
                skipped_all_wrong += 1
            elif n_ok == len(accs):
                skipped_all_right += 1
        for a_val, ok_val in zip(advantages, accs):
            if (not ok_val) and a_val > 1e-6:
                paw_violations += 1
        if replay_mixed and is_mixed_group and int(case.get("_replay_count", 0)) < 1:
            rcase = dict(case)
            rcase["_replay_count"] = int(case.get("_replay_count", 0)) + 1
            replay_buffer.append(rcase)
        valid_items = [
            (r["encoded"], adv)
            for r, adv in zip(rollouts, advantages)
            if r["encoded"] is not None and abs(adv) > 1e-6
        ]

        step_loss = 0.0
        step_kl = 0.0
        step_clip_low = 0.0
        step_clip_high = 0.0
        step_abs_logr = 0.0

        if has_signal and valid_items:
            # 2. Precompute pi_old and pi_ref token log-probs (strictly eval / dropout=0, no grad)
            model.eval()
            cached: list[tuple[Any, Any, Any, Any, float]] = []
            for (ids_list, mask_list), adv in valid_items:
                ids_t = torch.tensor([ids_list], dtype=torch.long, device="cuda")
                mask_t = torch.tensor(mask_list[1:], dtype=torch.float32, device="cuda")
                if mask_t.sum().item() < 1e-3:
                    continue
                model.set_adapter("default")
                lp_old = _token_logprobs(model, ids_t, with_grad=False).detach()
                model.set_adapter("ref")
                lp_ref = _token_logprobs(model, ids_t, with_grad=False).detach()
                cached.append((ids_t, mask_t, lp_old, lp_ref, adv))

            # 3. Multi-epoch PPO/DAPO policy updates with deterministic no-dropout forward
            # (model.train() enables gradient checkpointing while _set_dropout_eval eliminates dropout noise;
            #  ppo_epochs >= 2 makes epoch >= 1 run with genuine ratio != 1.0 so DAPO Clip-Higher activates!)
            if cached:
                model.set_adapter("default")
                model.config.use_cache = False
                base_model.config.use_cache = False
                model.train()
                _set_dropout_eval(model)
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

                n_valid = len(cached)
                clip_hi = float(args.clip_eps_high) if args.clip_eps_high is not None else float(args.clip_eps)
                total_group_weight = sum(float(m.sum().item()) for _, m, _, _, _ in cached) if args.token_level_loss else 0.0

                ep_losses: list[float] = []
                ep_kls: list[float] = []
                step_c_lo, step_c_hi, step_c_tot, step_logr_sum = 0, 0, 0, 0.0

                for _ppo_ep in range(ppo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    ep_loss = 0.0
                    ep_kl = 0.0
                    for ids_t, mask_t, lp_old, lp_ref, adv in cached:
                        lp_new = _token_logprobs(model, ids_t, with_grad=True)
                        log_ratio = torch.clamp(lp_new - lp_old, -5.0, 5.0)
                        ratio = torch.exp(log_ratio)
                        adv_t = torch.tensor(adv, dtype=torch.float32, device="cuda")
                        surr1 = ratio * adv_t
                        surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + clip_hi) * adv_t
                        pg_obj = torch.minimum(surr1, surr2)

                        # Audit genuine PPO/DAPO clipping activation on active assistant tokens
                        with torch.no_grad():
                            active = mask_t > 0.0
                            n_act = int(active.sum().item())
                            if n_act > 0:
                                step_c_lo += int(((ratio < (1.0 - args.clip_eps)) & active).sum().item())
                                step_c_hi += int(((ratio > (1.0 + clip_hi)) & active).sum().item())
                                step_c_tot += n_act
                                step_logr_sum += float(log_ratio.abs()[active].sum().item())

                        # Schulman k3 Monte Carlo KL estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1
                        log_r = torch.clamp(lp_ref - lp_new, -10.0, 10.0)
                        kl_tok = torch.exp(log_r) - log_r - 1.0

                        traj_denom = mask_t.sum().clamp_min(1.0)
                        if args.token_level_loss and total_group_weight > 0.0:
                            loss_scaled = -((pg_obj - args.beta * kl_tok) * mask_t).sum() / total_group_weight
                            loss_scaled.backward()
                            ep_loss += float(loss_scaled.detach().item())
                        else:
                            loss_i = -((pg_obj - args.beta * kl_tok) * mask_t).sum() / traj_denom
                            (loss_i / n_valid).backward()
                            ep_loss += float(loss_i.detach().item()) / n_valid
                        ep_kl += float((kl_tok.detach() * mask_t).sum().item() / traj_denom.item()) / n_valid

                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    opt_steps_done += 1
                    ep_losses.append(ep_loss)
                    ep_kls.append(ep_kl)

                step_loss = sum(ep_losses) / len(ep_losses)
                step_kl = sum(ep_kls) / len(ep_kls)
                if step_c_tot > 0:
                    step_clip_low = step_c_lo / step_c_tot
                    step_clip_high = step_c_hi / step_c_tot
                    step_abs_logr = step_logr_sum / step_c_tot
                    total_clip_low += step_c_lo
                    total_clip_high += step_c_hi
                    total_ratio_toks += step_c_tot
                updates_done += 1
                if is_mixed_group:
                    mixed_updates += 1
                rolling_kls.append(step_kl)
                torch.cuda.empty_cache()
                if save_every_updates > 0 and updates_done % save_every_updates == 0 and (target_updates == 0 or updates_done < target_updates):
                    ckpt_u = args.output_dir / f"checkpoint-upd{updates_done}"
                    model.set_adapter("default")
                    model.save_pretrained(str(ckpt_u), selected_adapters=["default"])
        else:
            skipped_zero_var += 1

        rec = {
            "step": step_idx + 1,
            "qa_id": case["qa_id"],
            "task_id": case["task_id"],
            "modality": modality,
            "mean_reward": round(sum(rewards) / len(rewards), 4),
            "mean_acc": round(sum(accs) / len(accs), 4),
            "updated": bool(has_signal and valid_items),
            "loss": round(step_loss, 5),
            "kl": round(step_kl, 5),
            "clip_frac_low": round(step_clip_low, 5),
            "clip_frac_high": round(step_clip_high, 5),
            "mean_abs_log_ratio": round(step_abs_logr, 5),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 9),
            "high_reward_wrong_cum": high_reward_wrong_total,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        if (step_idx + 1) % 10 == 0 or (step_idx + 1) == args.max_steps or (target_updates > 0 and updates_done >= target_updates):
            w = min(20, len(rolling_rewards))
            avg_r = sum(rolling_rewards[-w:]) / w
            avg_a = sum(rolling_accs[-w:]) / w * 100.0
            avg_kl = (sum(rolling_kls[-w:]) / len(rolling_kls[-w:])) if rolling_kls else 0.0
            c_lo_pct = 100.0 * total_clip_low / max(1, total_ratio_toks)
            c_hi_pct = 100.0 * total_clip_high / max(1, total_ratio_toks)
            print(
                f"[GRPO {step_idx+1:3d}/{args.max_steps}] upd={updates_done} (mix={mixed_updates}, opt={opt_steps_done}) "
                f"skip={skipped_zero_var} (0ok={skipped_all_wrong},allok={skipped_all_right}) rpl={replayed_prompts} "
                f"| R20={avg_r:+.3f} Acc20={avg_a:5.1f}% KL20={avg_kl:.4f} clip={c_lo_pct:.2f}%/{c_hi_pct:.2f}% HRW={high_reward_wrong_total} PAW={paw_violations} "
                f"| lr={optimizer.param_groups[0]['lr']:.2e} elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

        if args.save_every > 0 and (step_idx + 1) % args.save_every == 0 and (step_idx + 1) < args.max_steps:
            ckpt = args.output_dir / f"checkpoint-{step_idx+1}"
            model.set_adapter("default")
            model.save_pretrained(str(ckpt), selected_adapters=["default"])
        step_idx += 1

    # Save final trained policy adapter cleanly (only "default" adapter weights!)
    model.set_adapter("default")
    model.save_pretrained(str(args.output_dir), selected_adapters=["default"])
    tokenizer.save_pretrained(str(args.output_dir))
    summary = {
        "total_steps": step_idx,
        "updates_done": updates_done,
        "mixed_updates": mixed_updates,
        "opt_steps_done": opt_steps_done,
        "ppo_epochs": ppo_epochs,
        "skipped_zero_var": skipped_zero_var,
        "skipped_all_wrong": skipped_all_wrong,
        "skipped_all_right": skipped_all_right,
        "replayed_prompts": replayed_prompts,
        "dropped_overlong": dropped_overlong,
        "sv_oof_matched": sv_oof_matched,
        "sv_oof_fallback": sv_oof_fallback,
        "clip_frac_low_overall": round(total_clip_low / max(1, total_ratio_toks), 5),
        "clip_frac_high_overall": round(total_clip_high / max(1, total_ratio_toks), 5),
        "high_reward_wrong_total": high_reward_wrong_total,
        "paw_violations_total": paw_violations,
        "paw_zero": paw_zero,
        "mixed_only": mixed_only,
        "curriculum_easy_to_hard": bool(getattr(args, "curriculum_easy_to_hard", False)),
        "replay_mixed": replay_mixed,
        "target_updates": target_updates,
        "mean_reward_all": round(sum(rolling_rewards) / max(1, len(rolling_rewards)), 4),
        "mean_acc_all": round(sum(rolling_accs) / max(1, len(rolling_accs)), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "sft_adapter": str(args.sft_adapter),
        "reward_mode": args.reward_mode,
        "adv_mode": args.adv_mode,
        "seed": int(args.seed),
        "lr": float(args.lr),
        "beta": float(args.beta),
        "temperature": float(args.temperature),
        "group_size": int(args.group_size),
        "study_limit": int(args.study_limit),
        "sv_limit": int(args.sv_limit),
        "text_limit": int(args.text_limit),
        "clip_eps": args.clip_eps,
        "clip_eps_high": args.clip_eps_high,
        "token_level_loss": args.token_level_loss,
        "tool_turn_weight": args.tool_turn_weight,
        "include_text": args.include_text,
        "max_seq_len": args.max_seq_len,
        "lr_schedule": getattr(args, "lr_schedule", "cosine"),
    }
    (args.output_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("GRPO training complete:", json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--study-bundle", type=Path, required=True)
    parser.add_argument("--sv-bundle", type=Path, default=None)
    parser.add_argument("--sv-cohort", type=Path, default=None)
    parser.add_argument("--text-cohort", type=Path, default=None)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--oof-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reward-mode", choices=["harness", "harness_v2", "harness_v3", "harness_v3_nocf", "harness_v3_cf", "outcome_only"], default="harness")
    parser.add_argument("--adv-mode", choices=["std", "dr_grpo"], default="std")
    parser.add_argument("--min-reward-spread", type=float, default=0.15)
    parser.add_argument("--include-text", action="store_true")
    parser.add_argument("--hard-only", action="store_true")
    parser.add_argument("--curriculum-easy-to-hard", action="store_true", help="Order Train-only prompts in 3-stage clinical complexity curriculum.")
    parser.add_argument("--paw-zero", action="store_true", help="Enforce Positive-Advantage-Wrong=0 (block all-wrong updates and clamp wrong adv<=0).")
    parser.add_argument("--mixed-only", action="store_true", help="DAPO dynamic outcome filter: update only on mixed groups (0 < sum(accs) < G).")
    parser.add_argument("--replay-mixed", action="store_true", help="Queue one deferred follow-up pass on mixed-outcome learnable frontier prompts.")
    parser.add_argument("--target-updates", type=int, default=0, help="Stop after N effective updates and align cosine LR schedule to N * ppo_epochs.")
    parser.add_argument("--save-every-updates", type=int, default=0, help="Save intermediate adapter checkpoint every K effective updates.")
    parser.add_argument("--correction-mode", default="none")
    parser.add_argument("--correction-cache", type=Path, nargs="*", default=[])
    parser.add_argument("--study-limit", type=int, default=220)
    parser.add_argument("--sv-limit", type=int, default=60)
    parser.add_argument("--text-limit", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=240)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--ppo-epochs", type=int, default=2, help="PPO/DAPO policy update epochs per rollout group (>=2 activates clipping).")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lr-schedule", choices=["cosine", "constant_warmup"], default="cosine")
    parser.add_argument("--expected-updates", type=int, default=0, help="Expected total optimizer steps for LR schedule (0 = auto-estimate).")
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--clip-eps-high", type=float, default=None, help="Optional DAPO asymmetric upper clip epsilon (e.g. 0.28).")
    parser.add_argument("--token-level-loss", action="store_true", help="Dr. GRPO group-level token normalization (removes length bias).")
    parser.add_argument("--tool-turn-weight", type=float, default=1.0, help="Relative loss weight on earlier tool-calling assistant turns vs 1.0 on the final decision turn.")
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-seq-len", type=int, default=5120)
    parser.add_argument("--max-turns", type=int, default=7)
    parser.add_argument("--max-tool-calls", type=int, default=10)
    parser.add_argument("--allow-oof-hash-fallback", action="store_true")
    parser.add_argument("--save-every", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.umask(0o077)
    train_grpo(args)


if __name__ == "__main__":
    main()
