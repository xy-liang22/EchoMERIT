"""Check the public checkout for private assets, broken local links, and syntax errors."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {".dcm", ".dicom", ".avi", ".mp4", ".pt", ".pth", ".ckpt", ".safetensors", ".npz", ".npy", ".sqlite", ".sqlite3", ".db", ".jsonl"}
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv"}


def check_release(root=ROOT):
    errors = []
    counts = {"files": 0, "python_files": 0, "markdown_links": 0}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_PARTS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.is_symlink():
            errors.append(f"Symlink is not part of the source-only release: {rel}")
            continue
        if not path.is_file():
            continue
        counts["files"] += 1
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or "_PRIVATE" in path.name:
            errors.append(f"Restricted/generated asset: {rel}")
        if path.stat().st_size > 2_000_000:
            errors.append(f"Unexpected large file: {rel}")
        if path.suffix not in {".py", ".md", ".yaml", ".yml", ".json", ".toml", ".cff", ".sh", ".tex"}:
            continue
        text = path.read_text(encoding="utf-8")
        if path.resolve() != Path(__file__).resolve() and re.search(r"/(?:home/(?:robus|cinnie)|mnt/[a-z])/|RobUS-Workstation|192\.168\.31\.87|deepseek_api_key\.txt", text):
            errors.append(f"Personal/lab location: {rel}")
        if re.search(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{24,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)", text):
            errors.append(f"Possible credential: {rel}")
        if path.suffix == ".json":
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as error:
                errors.append(f"Invalid JSON: {rel}: {error}")
            else:
                stack = [payload]
                case_keys = {"subject_id", "patient_ref", "study_handle", "study_id", "measurement_id", "dicom_path"}
                while stack:
                    value = stack.pop()
                    if isinstance(value, dict):
                        if case_keys.intersection(value):
                            errors.append(f"Case-level JSON fields require explicit publication review: {rel}")
                            break
                        stack.extend(value.values())
                    elif isinstance(value, list):
                        stack.extend(value)
        if path.suffix == ".py":
            counts["python_files"] += 1
            try:
                ast.parse(text, filename=str(rel))
            except SyntaxError as error:
                errors.append(f"Python syntax: {rel}: {error}")
        if path.suffix == ".md":
            for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
                if target.startswith(("https://", "http://", "#", "mailto:")):
                    continue
                target = target.split("#")[0]
                counts["markdown_links"] += 1
                if target and not (path.parent / target).exists():
                    errors.append(f"Broken local Markdown link: {rel} -> {target}")
    return {"ok": not errors, "counts": counts, "errors": errors}


if __name__ == "__main__":
    report = check_release()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)
