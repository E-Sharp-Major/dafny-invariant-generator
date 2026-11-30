import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from application.ports import LLMClient  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_provider_registry():
    snapshot = dict(LLMClient._registry)
    yield
    LLMClient._registry.clear()
    LLMClient._registry.update(snapshot)


@pytest.fixture
def dfy_file(tmp_path):
    path = tmp_path / "program.dfy"
    path.write_text("method M() {}\n", encoding="utf-8")
    return path


@pytest.fixture
def fake_dafny(tmp_path, monkeypatch):
    """Return a factory that builds a fake Dafny executable printing fixed output"""
    counter = 0
    # Paths go through environment variables, not into the launcher text: cmd.exe reads
    # batch files in the console codepage and would mangle non-ASCII characters in them
    monkeypatch.setenv("FAKE_DAFNY_PYTHON", sys.executable)

    def make(output="", code=0, sleep=0.0, body=None):
        nonlocal counter
        counter += 1
        impl = tmp_path / f"fake_dafny_{counter}.py"
        if body is None:
            body = (
                "import sys, time\n"
                f"time.sleep({sleep!r})\n"
                f"sys.stdout.buffer.write({output.encode('utf-8')!r})\n"
                f"sys.exit({code})\n"
            )
        impl.write_text(body, encoding="utf-8")
        monkeypatch.setenv(f"FAKE_DAFNY_IMPL_{counter}", str(impl))
        if os.name == "nt":
            launcher = tmp_path / f"fake_dafny_{counter}.cmd"
            launcher.write_text(
                f'@"%FAKE_DAFNY_PYTHON%" "%FAKE_DAFNY_IMPL_{counter}%" %*\r\n', encoding="ascii"
            )
        else:
            launcher = tmp_path / f"fake_dafny_{counter}"
            launcher.write_text(
                f'#!/bin/sh\nexec "$FAKE_DAFNY_PYTHON" "$FAKE_DAFNY_IMPL_{counter}" "$@"\n',
                encoding="ascii",
            )
            launcher.chmod(0o755)
        return str(launcher)

    return make


class FakeLMStudio:
    def __init__(self):
        self.base_url = ""
        self.root_url = ""
        self.chat_reply = {"choices": [{"message": {"content": "invariant 0 <= i"}}]}
        self.chat_status = 200
        self.models_reply = {
            "models": [
                {"type": "llm", "key": "qwen2.5-coder-3b-instruct",
                 "loaded_instances": [{"id": "qwen2.5-coder-3b-instruct",
                                       "config": {"context_length": 4096}}]},
                {"type": "llm", "key": "llama-3.2-3b-instruct", "loaded_instances": []},
                {"type": "embedding", "key": "nomic-embed", "loaded_instances": []},
            ]
        }
        self.models_status = 200
        self.models_raw = None
        self.delay = 0.0
        self.last_chat = None
        self.last_headers: dict[str, str] | None = None
        self.chat_count = 0
        self.paths = []


@pytest.fixture
def lmstudio():
    fake = FakeLMStudio()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args, **kvargs):
            pass

        def _send(self, status, body, raw=None):
            data = raw if raw is not None else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            fake.paths.append(self.path)
            time.sleep(fake.delay)
            if self.path == "/api/v1/models":
                self._send(fake.models_status, fake.models_reply, fake.models_raw)
            else:
                self._send(404, {})

        def do_POST(self):
            fake.paths.append(self.path)
            fake.chat_count += 1
            fake.last_headers = {k.lower(): v for k, v in self.headers.items()}
            fake.last_chat = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(fake.delay)
            self._send(fake.chat_status, fake.chat_reply)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    fake.root_url = f"http://127.0.0.1:{server.server_port}"
    fake.base_url = f"{fake.root_url}/v1"
    yield fake
    server.shutdown()
    server.server_close()
