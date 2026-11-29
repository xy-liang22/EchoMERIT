"""Plugin base classes (`BaseTool`, `ToolContext`) and config-driven `ToolRegistry`.

Every SonoHarness tool lives in its own standalone plugin module and subclasses `BaseTool`.
Tools can be enabled, disabled, configured, or extended with external plugins purely via
Python lists or YAML/JSON config files — making cross-task and cross-organ transfer trivial.
"""

from __future__ import annotations

import importlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.evidence import EvidenceStore
from ..core.study_backend import StudyCacheBackend
from ..memory.store import SonoMemory


@dataclass
class ToolContext:
    """Episode-scoped runtime context passed into every tool execution."""

    study_id: str | None = None
    backend: StudyCacheBackend | None = None
    memory: SonoMemory | None = None
    spatial_assets: dict[str, Any] = field(default_factory=dict)
    specialist_cfg: dict[str, Any] | None = None
    output_dir: Path | None = None
    store: EvidenceStore = field(init=False)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.store = EvidenceStore(study_id=self.study_id)
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir)


class BaseTool(ABC):
    """Abstract base class for every pluggable SonoHarness tool."""

    name: str = ""
    requires_study: bool = False
    requires_spatial: bool = False

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)

    def is_available(self, ctx: ToolContext) -> bool:
        """Return whether this tool is compatible with the modality attached to `ctx`."""
        if self.requires_study and ctx.study_id is None:
            return False
        if self.requires_spatial and not ctx.spatial_assets:
            return False
        return True

    @abstractmethod
    def schema(self, ctx: ToolContext) -> dict[str, Any]:
        """Return OpenAI/Qwen3 Hermes function schema."""
        ...

    @abstractmethod
    def execute(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        """Execute tool logic against `ctx` and return a normalized result dict."""
        ...


class ToolRegistry:
    """Config-driven registry managing pluggable `BaseTool` instances."""

    def __init__(self, tools: list[BaseTool] | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        if not tool.name:
            raise ValueError(f"Tool class {type(tool).__name__} must define a non-empty `name`")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def register_plugin(self, spec: str, options: dict[str, Any] | None = None) -> BaseTool:
        """Dynamically load and register a `module.path:ToolClass` plugin."""
        if ":" not in spec:
            raise ValueError(f"Plugin spec must have format 'module.path:ClassName', got '{spec}'")
        mod_name, cls_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        tool = cls(**(options or {}))
        if not isinstance(tool, BaseTool):
            raise TypeError(f"Plugin '{spec}' must instantiate a BaseTool subclass")
        self.register(tool)
        return tool

    def schemas(self, ctx: ToolContext) -> list[dict[str, Any]]:
        """Return Hermes function schemas for all registered tools compatible with `ctx`."""
        return [tool.schema(ctx) for tool in self._tools.values() if tool.is_available(ctx)]

    def call(self, name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        """Dispatch a tool call with uniform timing and exception wrapping."""
        t0 = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return {
                "status": "error",
                "tool": name,
                "error": f"Unknown or disabled tool: '{name}'. Registered: {self.names()}",
                "wall_seconds": round(time.perf_counter() - t0, 4),
            }
        if not tool.is_available(ctx):
            return {
                "status": "unsupported",
                "tool": name,
                "error": f"Tool '{name}' is not compatible with the input modality attached to this episode.",
                "wall_seconds": round(time.perf_counter() - t0, 4),
            }
        try:
            out = tool.execute(args, ctx)
            out.setdefault("tool", name)
            out.setdefault("wall_seconds", round(time.perf_counter() - t0, 4))
            return out
        except Exception as err:
            return {
                "status": "error",
                "tool": name,
                "error": f"{type(err).__name__}: {str(err)[:220]}",
                "wall_seconds": round(time.perf_counter() - t0, 4),
            }

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any] | str | Path | list[str] | None = None,
        *,
        builtin_factories: dict[str, type[BaseTool]] | None = None,
    ) -> "ToolRegistry":
        """Build a ToolRegistry from a YAML/JSON file, dict, or list of enabled tool names."""
        from . import BUILTIN_TOOL_CLASSES

        factories = builtin_factories if builtin_factories is not None else BUILTIN_TOOL_CLASSES

        if config is None:
            return cls([factory() for factory in factories.values()])

        if isinstance(config, (str, Path)):
            p = Path(config)
            text = p.read_text(encoding="utf-8")
            if p.suffix.lower() in {".yaml", ".yml"}:
                import yaml

                cfg = yaml.safe_load(text) or {}
            else:
                cfg = json.loads(text)
        elif isinstance(config, list):
            cfg = {"enabled_tools": list(config)}
        elif isinstance(config, dict):
            cfg = config
        else:
            raise TypeError(f"Unsupported tool config type: {type(config).__name__}")

        enabled = cfg.get("enabled_tools")
        if enabled is None:
            enabled = list(factories.keys())
        tool_options: dict[str, dict[str, Any]] = cfg.get("tool_options") or {}
        custom_plugins: list[Any] = cfg.get("custom_plugins") or []

        registry = cls()
        for name in enabled:
            if name not in factories:
                raise ValueError(f"Unknown built-in tool '{name}'. Available: {sorted(factories)}")
            opts = tool_options.get(name) or {}
            registry.register(factories[name](**opts))

        for plug in custom_plugins:
            if isinstance(plug, str):
                registry.register_plugin(plug)
            elif isinstance(plug, dict) and plug.get("class"):
                registry.register_plugin(plug["class"], plug.get("options"))
            else:
                raise ValueError(f"Invalid custom_plugins entry: {plug}")

        return registry
