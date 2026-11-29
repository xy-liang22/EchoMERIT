"""Exercise the public API CLI against a local synthetic server, without model weights."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading


ROOT = Path(__file__).resolve().parents[2]


def test_native_api_cli_with_runtime_guard(tmp_path):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(payload)
            has_observation = any(message["role"] == "tool" for message in payload["messages"])
            if has_observation:
                message = {"role": "assistant", "content": "Answer: 55 % [e1]"}
            else:
                message = {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "synthetic_call", "type": "function", "function": {
                        "name": "predict_echo",
                        "arguments": json.dumps({"model": "panecho", "concepts": ["EF"]}),
                    }}],
                }
            response = json.dumps({"model": "synthetic-api", "choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        config = {
            "data_root": str(tmp_path / "data"),
            "processed_root": str(tmp_path / "data/processed"),
            "results_root": str(tmp_path / "data/results"),
            "pretrained_root": str(tmp_path / "data/pretrained"),
            "cache_root": str(tmp_path / "data/cache"),
            "datasets": {"mimic_iv_echo": str(tmp_path / "data/raw")},
            "models": {"text_audit_model": str(tmp_path / "data/model-not-needed")},
        }
        paths = tmp_path / "paths.json"
        paths.write_text(json.dumps(config))
        api = tmp_path / "api.json"
        api.write_text(json.dumps({
            "base_url": endpoint, "approved_base_urls": [endpoint], "model": "synthetic-api",
            "auth_mode": "none", "clinical_data_allowed": True,
        }))
        actor = tmp_path / "actor.json"
        actor.write_text(json.dumps({"items": [{
            "qa_id": "synthetic_api_ef", "study_handle": "synthetic_study",
            "question": "What is the LVEF in percent?", "options": None,
        }]}))
        bundle = tmp_path / "bundle.json"
        bundle.write_text(json.dumps({"actor_safe": True, "studies": {
            "synthetic_study": {"inventory": {"video_count": 1}, "predictions": {"panecho": {"EF": 55.0}}}
        }}))
        output = tmp_path / "data/results/synthetic_run"
        result = subprocess.run([
            sys.executable, "-B", str(ROOT / "scripts/sonoharness/run_agent.py"), "run",
            "--paths", str(paths), "--api-config", str(api), "--planner-mode", "api",
            "--actor-inputs", str(actor), "--bundle", str(bundle), "--arms", "base",
            "--output-dir", str(output),
        ], capture_output=True, text=True, timeout=30,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        assert result.returncode == 0, result.stderr + result.stdout
        episode = json.loads((output / "base/synthetic_api_ef.json").read_text())
        assert episode["final"]["decision"] == "ANSWER"
        assert episode["final"]["numeric_value"] == 55.0
        assert all(json.loads((output / "gt_guard.json").read_text())["checks"].values())
        assert len(requests) == 2
        assert len(list((output / "api_audit").glob("*.json"))) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
