"""LLM Planner backends (LocalQwenPlanner, APIPlanner, FixtureProvider) and Hermes wire parser.

Self-contained: zero dependency on legacy v1 modules.
"""

from __future__ import annotations

import base64
import copy
import datetime
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


def _finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number exceeds finite float range")
    return result


def _reject_json_constant(_: str) -> Any:
    raise ValueError("Non-JSON numeric constant")


def strict_json_loads(value: str | bytes) -> Any:
    return json.loads(
        value,
        parse_float=_finite_json_float,
        parse_constant=_reject_json_constant,
    )


def normalize_call(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function", call)
    name = function.get("name")
    args = function.get("arguments", {})
    if isinstance(args, str):
        args = strict_json_loads(args)
    if not isinstance(name, str) or not isinstance(args, dict):
        raise ValueError("Tool name and argument object required")
    return {"id": call.get("id"), "name": name, "arguments": args}


def parse_hermes(raw: str, turn: int) -> dict[str, Any]:
    """Parse Qwen3 native Hermes `<tool_call>...</tool_call>` blocks and optional `<think>`."""
    reasoning = None
    if "</think>" in raw:
        reasoning, raw = raw.split("</think>", 1)
        reasoning = reasoning.removeprefix("<think>").strip()
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, re.S)
    if "<tool_call>" in raw and not blocks:
        raise ValueError("Incomplete Hermes tool call")
    calls = [
        normalize_call({"id": f"call_{turn}_{i}", "function": strict_json_loads(block)})
        for i, block in enumerate(blocks)
    ]
    content = re.sub(r"<tool_call>.*?</tool_call>", "", raw, flags=re.S).strip()
    result: dict[str, Any] = {"role": "assistant", "content": content or None}
    if calls:
        result["tool_calls"] = calls
    if reasoning is not None:
        result["reasoning_content"] = reasoning
    return result


def native_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize conversation history to OpenAI/Qwen chat-completions wire format."""
    wire = []
    for message in messages:
        item = {
            k: copy.deepcopy(message[k])
            for k in ("role", "content", "tool_call_id", "name", "reasoning_content")
            if k in message
        }
        if not isinstance(item.get("content"), (str, type(None))):
            item["content"] = json.dumps(item["content"], ensure_ascii=False, allow_nan=False)
        if message.get("tool_calls"):
            item["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c["arguments"], ensure_ascii=False, allow_nan=False),
                    },
                }
                for c in message["tool_calls"]
            ]
        wire.append(item)
    return wire


def qwen_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain Qwen3 non-thinking prefixes in tool history (aligned with LLaMA-Factory qwen3)."""
    wire = native_messages(messages)
    for item in wire:
        if (
            item["role"] == "assistant"
            and item.get("tool_calls")
            and not item.get("content")
            and not item.get("reasoning_content")
        ):
            item["content"] = "<think>\n\n</think>\n"
            item["reasoning_content"] = ""
    return wire


@dataclass(frozen=True)
class APIConfig:
    base_url: str
    model: str
    approved_base_urls: tuple[str, ...]
    api_key_env: str = "ECHOMERIT_API_KEY"
    timeout_seconds: float = 45
    max_tokens: int = 1024
    response_format: str = "none"
    extra_body: dict[str, Any] = field(default_factory=dict)
    accepted_response_models: tuple[str, ...] = ()
    auth_mode: str = "bearer"
    backend_name: str = "api_planner"
    inference_deadline_epoch: float | None = None
    clinical_data_allowed: bool = False

    def __post_init__(self) -> None:
        if self.auth_mode not in {"bearer", "none"}:
            raise ValueError("auth_mode must be bearer or none")
        url = urllib.parse.urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.path != "/v1"
            or self.base_url not in self.approved_base_urls
        ):
            raise ValueError("An explicitly approved /v1 base URL is required")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Explicit model ID required")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 180:
            raise ValueError("Timeout must be in (0, 180] seconds")

    @classmethod
    def read(cls, path: str | Path) -> "APIConfig":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if any(k.lower() in {"api_key", "authorization", "password"} for k in obj):
            raise ValueError("Credentials must be supplied through an environment variable")
        unknown = set(obj) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError("Unknown API config fields: " + ", ".join(sorted(unknown)))
        obj["approved_base_urls"] = tuple(obj["approved_base_urls"])
        obj["accepted_response_models"] = tuple(obj.get("accepted_response_models", []))
        return cls(**obj)


class APIRequestError(RuntimeError):
    """Error text contains a safe category and audit ID, never a response body."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class APIClient:
    """Audited OpenAI-compatible HTTP client for approved local/lab model servers."""

    def __init__(self, config: APIConfig, log_root: str | Path):
        self.config = config
        self._secret = os.environ.get(config.api_key_env) if config.auth_mode == "bearer" else None
        if config.auth_mode == "bearer" and not self._secret:
            raise ValueError("Required API credential environment variable is unset")
        self.log_root = Path(log_root).resolve()
        if not self.log_root.is_dir():
            raise ValueError("Create a permitted audit directory before constructing APIClient")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self.records: list[dict[str, Any]] = []

    def _redact(self, value: str) -> str:
        if self._secret:
            value = value.replace(self._secret, "[REDACTED]")
        return re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9_.-]+", r"\1[REDACTED]", value)

    def request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        request_timeout = self.config.timeout_seconds
        if body is not None and self.config.inference_deadline_epoch is not None:
            remaining = self.config.inference_deadline_epoch - time.time()
            if remaining <= 0:
                raise APIRequestError("inference_deadline_reached; no request sent")
            request_timeout = min(request_timeout, remaining)
        audit_id = uuid.uuid4().hex
        row: dict[str, Any] = {
            "schema_version": "sonoharness.api_attempt.1",
            "attempt_id": audit_id,
            "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "method": "GET" if body is None else "POST",
            "url": self.config.base_url + path,
            "request": copy.deepcopy(body),
            "http_status": None,
            "response_json": None,
            "error": None,
        }
        data = None if body is None else json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        headers = {"Content-Type": "application/json"}
        if self.config.auth_mode == "bearer" and self._secret:
            headers["Authorization"] = "Bearer " + self._secret
        req = urllib.request.Request(row["url"], data=data, headers=headers)
        start = time.monotonic()
        raw = b""
        result = None
        failure = None
        try:
            try:
                response = self.opener.open(req, timeout=request_timeout)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                row["http_status"] = response.status
                raw = response.read()
            try:
                result = strict_json_loads(raw)
                row["response_json"] = result
            except (ValueError, UnicodeError):
                row["error"] = "non_json_response"
            if not 200 <= (row["http_status"] or 0) < 300:
                failure = f"http_{row['http_status']}"
            elif result is None:
                failure = "non_json_response"
        except Exception as error:
            failure = type(error).__name__
        finally:
            row["seconds"] = time.monotonic() - start
            safe_bytes = raw.replace(self._secret.encode(), b"[REDACTED]") if self._secret else raw
            row["raw_response_base64"] = base64.b64encode(safe_bytes).decode()
            row["error"] = failure or row["error"]
            row = json.loads(self._redact(json.dumps(row, ensure_ascii=False, allow_nan=False)))
            with (self.log_root / f"{audit_id}.json").open("x", encoding="utf8") as handle:
                os.chmod(handle.name, 0o600)
                json.dump(row, handle, ensure_ascii=False, indent=2, allow_nan=False)
            self.records.append(row)
        if failure:
            raise APIRequestError(f"{failure}; attempt_id={audit_id}")
        return row


class APIPlanner:
    """Native OpenAI Chat Completions planner (e.g. local laboratory DeepSeek server)."""

    def __init__(self, config: APIConfig, log_root: str | Path):
        self.config = config
        self.client = APIClient(config, log_root)
        self.metadata = {
            "backend": config.backend_name,
            "model": config.model,
            "protocol": "native_chat_completions",
        }

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int) -> tuple[dict[str, Any], dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": native_messages(messages),
            "max_tokens": self.config.max_tokens,
            "temperature": 0,
            "stream": False,
            **copy.deepcopy(self.config.extra_body),
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        row = self.client.request("/chat/completions", body)
        result = row["response_json"]
        choices = result.get("choices") or []
        if len(choices) != 1:
            raise APIRequestError("Invalid completion choices")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            raise APIRequestError("Completion truncated")
        original = choice.get("message") or {}
        message: dict[str, Any] = {"role": "assistant", "content": original.get("content")}
        if "reasoning_content" in original:
            message["reasoning_content"] = original["reasoning_content"]
        calls = [normalize_call(c) for c in original.get("tool_calls") or []]
        if calls:
            message["tool_calls"] = calls
        if not calls and not message["content"]:
            raise APIRequestError("Empty final response")
        return message, {
            "usage": result.get("usage", {}),
            "seconds": row["seconds"],
            "attempt_id": row["attempt_id"],
        }


class LocalQwenPlanner:
    """Local HuggingFace Qwen3-8B planner using native Hermes tool-calling chat template."""

    def __init__(self, model_path: str | Path, max_tokens: int = 768, adapter_path: str | Path | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if "tools" not in (self.tokenizer.chat_template or ""):
            raise ValueError("Tokenizer has no native tools template")
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .eval()
            .cuda()
        )
        if adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                self.model, str(adapter_path), is_trainable=False
            ).eval()
        self.max_tokens = max_tokens
        self.metadata = {
            "backend": "qwen3-8b",
            "model": str(model_path),
            "protocol": "qwen_hermes",
            "thinking": False,
            "adapter": str(adapter_path) if adapter_path is not None else None,
            "generation": {
                "max_new_tokens": max_tokens,
                "do_sample": False,
                "dtype": "bfloat16",
                "attention_implementation": "sdpa",
            },
        }

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int) -> tuple[dict[str, Any], dict[str, Any]]:
        wire = qwen_messages(messages)
        text = self.tokenizer.apply_chat_template(
            wire,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        if inputs["input_ids"].shape[1] > 24000:
            raise ValueError("Context exceeds the engineering inference budget")
        start = time.monotonic()
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        count = int(output.shape[1] - inputs["input_ids"].shape[1])
        self.last_debug = {"tokenized_prompt": text, "raw_completion": raw}
        cost = {
            "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]), "completion_tokens": count},
            "seconds": time.monotonic() - start,
        }
        if count >= self.max_tokens:
            raise ValueError("Completion truncated at generation budget")
        message = parse_hermes(raw, turn)
        message.setdefault("reasoning_content", "")
        return message, cost


class FixtureProvider:
    """Deterministic scripted CPU planner for unit tests."""

    metadata = {"backend": "fixture", "model": "scripted_cpu"}

    def __init__(self, responses: list[Any]):
        self.responses = iter(responses)

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], turn: int) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            message = next(self.responses)
        except StopIteration as err:
            raise ValueError("Fixture provider exhausted its responses") from err
        return (message(messages, tools, turn) if callable(message) else message), {}
