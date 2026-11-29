"""Episode Evidence Store and in-process Ground-Truth Runtime Guard.

Strictly GT-free: never reads structured clinical measurement tables or dataset answers.
`install_runtime_guard` provides an irreversible cooperative audit-hook read boundary
for the actor process (blocking dataset roots, structured-measurement.csv, and SQLite).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

FORBIDDEN_CACHE_KEYS = frozenset({
    "answer",
    "expected_answer",
    "oracle_evidence",
    "ground_truth",
    "source_rows",
    "restricted_reference",
    "measurement_id",
    "subject_id",
    "target",
    "label_quality",
})


def validate_cache(value: Any) -> None:
    """Recursively verify that a runtime cache/bundle artifact contains zero ground-truth keys."""
    if isinstance(value, dict):
        if FORBIDDEN_CACHE_KEYS & value.keys():
            raise ValueError("Target fields found in runtime asset")
        for child in value.values():
            validate_cache(child)
    elif isinstance(value, list):
        for child in value:
            validate_cache(child)


class EvidenceStore:
    """Episode-local evidence store (e1, e2, ...) with strict parent lineage and provenance."""

    def __init__(self, study_id: str | None = None):
        self.study_id = study_id
        self.records: dict[str, dict[str, Any]] = {}

    def add(
        self,
        *,
        concept: str,
        value: Any,
        unit: str | None = None,
        method: str = "model_estimate",
        source_model: str = "deterministic",
        native_head: str | None = None,
        parents: list[str] | None = None,
        calibration: dict[str, Any] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        for pid in parents or []:
            if pid not in self.records:
                raise ValueError(f"Unknown parent evidence ID: {pid}")
        eid = f"e{len(self.records) + 1}"
        rec = {
            "evidence_id": eid,
            "concept": concept,
            "native_head": native_head,
            "value": value,
            "unit": unit,
            "method": method,
            "source_model": source_model,
            "parents": list(parents or []),
            "provenance": {"study_id": self.study_id, **(provenance or {})},
        }
        if calibration is not None:
            rec["calibration"] = calibration
        self.records[eid] = rec
        return rec

    def get(self, eid: str) -> dict[str, Any]:
        if eid not in self.records:
            raise ValueError(f"Unknown evidence ID '{eid}'. Visible: {sorted(self.records)}")
        return self.records[eid]


def install_runtime_guard(
    *,
    forbidden_roots: list[str | Path],
    allowed_data_roots: list[str | Path],
    writable_roots: list[str | Path] | tuple[str | Path, ...] = (),
) -> dict[str, int]:
    """Install a Python audit-hook read/SQLite barrier isolating the Actor from ground-truth data."""
    forbidden = [Path(p).resolve() for p in forbidden_roots]
    allowed = [Path(p).resolve() for p in allowed_data_roots]
    writable = [Path(p).resolve() for p in writable_roots]
    state = {"blocked_reads": 0, "blocked_sqlite": 0}
    sensitive = {
        "structured-measurement.csv",
        "structured-measurement.csv.gz",
        "echo-study-list.csv",
        "echo-record-list.csv",
        "MIMICEchoQA.json",
    }

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "sqlite3.connect":
            state["blocked_sqlite"] += 1
            raise PermissionError("Image actor cannot access SQLite")
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        mode = args[1] if len(args) > 1 else "r"
        flags = args[2] if len(args) > 2 else 0
        writing = (mode is None and bool(flags & (os.O_WRONLY | os.O_RDWR))) or (
            mode is not None and any(c in str(mode) for c in "wax+")
        )
        banned = path.name in sensitive or path.suffix in {".sqlite", ".sqlite3", ".db"}
        inside = any(path.is_relative_to(p) for p in forbidden)
        exception = any(path.is_relative_to(p) for p in allowed)
        write_allowed = any(path.is_relative_to(p) for p in writable)
        if banned or (
            inside and ((writing and not write_allowed) or (not writing and not exception))
        ):
            state["blocked_reads"] += 1
            raise PermissionError(
                "Ground truth / non-runtime data is inaccessible to image actor"
            )

    sys.addaudithook(hook)
    return state


# Backward-compatible alias
EvidenceStoreV2 = EvidenceStore
