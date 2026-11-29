import os
import sys

"""Versioned, append-only actor caches. No reference-label payloads are accepted."""
import hashlib
import json
from pathlib import Path


def signature(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


class VisualCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, kind, spec):
        return signature({"kind": kind, "spec": spec})

    def read(self, kind, spec):
        path = self.root / kind / (self.key(kind, spec) + ".json")
        if not path.exists():
            return None
        value = json.loads(path.read_text())
        if value["signature"] != spec:
            raise ValueError("Cache signature mismatch")
        return value["payload"]

    def write(self, kind, spec, payload):
        # Clinical GT keys are not a valid visual cache schema.
        def check(x):
            if isinstance(x, dict):
                if {
                    "ground_truth",
                    "expected_answer",
                    "oracle_evidence",
                    "source_rows",
                    "measurement_id",
                    "subject_id",
                } & x.keys():
                    raise ValueError("Forbidden target in visual cache")
                for v in x.values():
                    check(v)
            elif isinstance(x, list):
                for v in x:
                    check(v)

        check(payload)
        path = self.root / kind / (self.key(kind, spec) + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        temporary = path.with_suffix("." + str(os.getpid()) + ".tmp")
        with temporary.open("x") as f:
            f.write(
                json.dumps(
                    {"signature": spec, "payload": payload}, indent=2, allow_nan=False
                )
                + "\n"
            )
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
        finally:
            temporary.unlink()


def file_identity(path):
    p = Path(path)
    s = p.stat()
    return {"path": str(p.resolve()), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def cache_write_guard(root):
    root = Path(root).resolve()
    state = {"blocked_cache_writes": 0}

    def hook(event, args):
        paths = []
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = (
                mode is None
                and bool(
                    flags
                    & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
                )
            ) or (mode is not None and any(x in str(mode) for x in "wax+"))
            if writing:
                paths = [args[0]]
        elif event in {"os.mkdir", "os.remove", "os.rmdir"}:
            paths = args[:1]
        elif event in {"os.rename", "os.link", "os.symlink"}:
            paths = args[:2]
        for value in paths:
            if isinstance(value, (str, bytes, os.PathLike)) and Path(
                os.fsdecode(value)
            ).resolve().is_relative_to(root):
                state["blocked_cache_writes"] += 1
                raise PermissionError("Pilot model cache is read-only")

    sys.addaudithook(hook)
    return state
