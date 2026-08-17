# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lighteval.models.endpoints.litellm_model import LiteLLMClient, LiteLLMModelConfig
from lighteval.utils.imports import is_package_available


# Size of the connection pool httpx uses when no explicit limit is given.
HTTPX_DEFAULT_MAX_CONNECTIONS = 100
CONCURRENT_REQUESTS = HTTPX_DEFAULT_MAX_CONNECTIONS + 20
# Long enough for every worker thread to have its request in flight at the same time.
SERVER_LATENCY = 0.5


class ConcurrencyRecorder:
    """Tracks how many requests a server handles simultaneously."""

    def __init__(self):
        self._lock = threading.Lock()
        self._in_flight = 0
        self.peak = 0

    def enter(self):
        with self._lock:
            self._in_flight += 1
            self.peak = max(self.peak, self._in_flight)

    def exit(self):
        with self._lock:
            self._in_flight -= 1


class ConcurrencyProbeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))

        self.server.recorder.enter()
        try:
            time.sleep(SERVER_LATENCY)
        finally:
            self.server.recorder.exit()

        payload = json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ConcurrencyProbeServer(ThreadingHTTPServer):
    """OpenAI compatible chat completion server measuring its peak concurrency."""

    daemon_threads = True
    # The default backlog (5) is too small for the number of connections we open at once.
    request_queue_size = 2 * CONCURRENT_REQUESTS

    def __init__(self, recorder: ConcurrencyRecorder):
        self.recorder = recorder
        super().__init__(("127.0.0.1", 0), ConcurrencyProbeHandler)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


@pytest.mark.skipif(not is_package_available("litellm"), reason="Skipping because missing the imports")
# litellm serves the first provider through its own http handler, and the second one through the
# openai sdk: both build their http client with a connection pool of 100 connections by default.
@pytest.mark.parametrize("model_name", ["hosted_vllm/test-model", "openai/test-model"])
def test_concurrent_requests_is_not_capped_by_the_default_connection_pool(monkeypatch, model_name):
    import litellm

    # Responses are cached on disk by default, which would short circuit the requests we count.
    monkeypatch.setattr(litellm, "cache", None)
    monkeypatch.setattr(litellm, "client_session", None)

    recorder = ConcurrencyRecorder()
    server = ConcurrencyProbeServer(recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        with tempfile.TemporaryDirectory() as cache_dir:
            config = LiteLLMModelConfig(
                model_name=model_name,
                base_url=server.base_url,
                api_key="test-key",
                concurrent_requests=CONCURRENT_REQUESTS,
                api_max_retry=1,
                cache_dir=cache_dir,
            )
            model = LiteLLMClient(config)
            prompts = [[{"role": "user", "content": f"question {i}"}] for i in range(CONCURRENT_REQUESTS)]
            responses = model._LiteLLMClient__call_api_parallel(prompts, False, 8, 1, None)
    finally:
        server.shutdown()
        server.server_close()

    assert [response.choices[0].message.content for response in responses] == ["ok"] * CONCURRENT_REQUESTS
    assert recorder.peak > HTTPX_DEFAULT_MAX_CONNECTIONS
