"""Reproduce langchain-mistralai chat HTTP failures on a mock transport.

The pinned ChatMistralAI maps status codes onto typed errors, then retries
only httpx.RequestError and httpx.StreamError. A 429 or 500 is classified
and is not retried. A transport error is retried. Malformed 200 bodies fail
on the first response. No provider key and no socket are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.pop("LANGCHAIN_API_KEY", None)
os.environ.pop("LANGSMITH_API_KEY", None)
os.environ.pop("MISTRAL_API_KEY", None)

import httpx
from langchain_mistralai import chat_models
from langchain_mistralai.chat_models import (
    ChatMistralAI,
    MistralAIAPIError,
    MistralAIAuthenticationError,
    MistralAIInvalidRequestError,
    MistralAIModelNotFoundError,
    MistralAIPermissionDeniedError,
    MistralAIRateLimitError,
)

HOST = "https://mistral.example.invalid/v1"
API_KEY = "synthetic-not-a-key"
# ChatMistralAI passes this value to tenacity.stop_after_attempt.
ATTEMPTS = 2
NO_RETRY_CEILING_S = 3.0

STATUS_TYPES = {
    400: MistralAIInvalidRequestError,
    401: MistralAIAuthenticationError,
    403: MistralAIPermissionDeniedError,
    404: MistralAIModelNotFoundError,
    422: MistralAIInvalidRequestError,
    429: MistralAIRateLimitError,
    500: MistralAIAPIError,
}


def pinned_root() -> Path:
    override = os.environ.get("OSI_UPSTREAM_ROOT")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "upstream"


def assert_pinned_install() -> str:
    """Fail unless the imported module is the installed copy of the pin."""
    installed = Path(chat_models.__file__)
    upstream = (
        pinned_root()
        / "libs"
        / "partners"
        / "mistralai"
        / "langchain_mistralai"
        / "chat_models.py"
    )
    installed_bytes = installed.read_bytes().replace(b"\r\n", b"\n")
    upstream_bytes = upstream.read_bytes().replace(b"\r\n", b"\n")
    installed_sha = hashlib.sha256(installed_bytes).hexdigest()
    upstream_sha = hashlib.sha256(upstream_bytes).hexdigest()
    if installed_sha != upstream_sha:
        raise SystemExit("installed chat_models.py does not match the pinned tree")
    location = installed.as_posix()
    if "site-packages" not in location:
        raise SystemExit(f"chat model import is not the installed package: {location}")
    return installed_sha


class Script:
    """Mock handler. Each call is counted. Nothing is sent on a socket."""

    def __init__(self, step):
        self.step = step
        self.calls = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "mistral.example.invalid":
            raise AssertionError(request.url.host)
        if not request.url.path.endswith("/chat/completions"):
            raise AssertionError(request.url.path)
        if request.headers.get("authorization") != f"Bearer {API_KEY}":
            raise AssertionError("unexpected authorization header")
        self.calls.append(request)
        return self.step(request)


def _model(script: Script) -> ChatMistralAI:
    client = httpx.Client(
        transport=httpx.MockTransport(script),
        base_url=HOST,
        trust_env=False,
        timeout=5.0,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
    )
    return ChatMistralAI(
        api_key=API_KEY,
        endpoint=HOST,
        client=client,
        max_retries=ATTEMPTS,
        temperature=0,
    )


def _invoke(script: Script):
    started = time.monotonic()
    try:
        result = _model(script).invoke("synthetic prompt")
    except Exception as exc:
        return exc, time.monotonic() - started, len(script.calls)
    return result, time.monotonic() - started, len(script.calls)


def _json_status(status: int, payload: dict):
    def step(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=payload, request=request)

    return step


def status_case(status: int) -> dict:
    body = {"message": f"synthetic status {status}"}
    exc, elapsed, attempts = _invoke(Script(_json_status(status, body)))
    expected = STATUS_TYPES.get(status, httpx.HTTPStatusError)
    return {
        "status": status,
        "type": type(exc).__name__,
        "exact": type(exc) is expected,
        "http_status_error": isinstance(exc, httpx.HTTPStatusError),
        "body_kept": f"synthetic status {status}" in str(exc),
        "attempts": attempts,
        "elapsed_s": round(elapsed, 3),
        "retried": attempts > 1,
    }


def transport_case() -> dict:
    def step(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("synthetic connect failure", request=request)

    exc, elapsed, attempts = _invoke(Script(step))
    return {
        "type": type(exc).__name__,
        "exact": type(exc) is httpx.ConnectError,
        "attempts": attempts,
        "elapsed_s": round(elapsed, 3),
    }


def malformed_json_case() -> dict:
    def step(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json", request=request)

    exc, elapsed, attempts = _invoke(Script(step))
    return {
        "type": type(exc).__name__,
        "exact": type(exc) is json.JSONDecodeError,
        "attempts": attempts,
        "elapsed_s": round(elapsed, 3),
    }


def malformed_role_case() -> dict:
    payload = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "user", "content": "not-an-assistant"},
                "finish_reason": "stop",
            }
        ]
    }
    exc, elapsed, attempts = _invoke(Script(_json_status(200, payload)))
    text = str(exc)
    return {
        "type": type(exc).__name__,
        "exact": type(exc) is ValueError and "assistant" in text,
        "attempts": attempts,
        "elapsed_s": round(elapsed, 3),
    }


def success_case() -> dict:
    payload = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "synthetic-ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    result, elapsed, attempts = _invoke(Script(_json_status(200, payload)))
    content = getattr(result, "content", None)
    return {
        "type": type(result).__name__,
        "content": content,
        "attempts": attempts,
        "elapsed_s": round(elapsed, 3),
    }


def collect() -> dict:
    pin = assert_pinned_install()
    mapped = [status_case(code) for code in (400, 401, 403, 404, 422, 429, 500)]
    unmapped = status_case(409)
    return {
        "pinned_chat_models_sha256": pin,
        "mapped": mapped,
        "unmapped_409": unmapped,
        "transport": transport_case(),
        "malformed_json": malformed_json_case(),
        "malformed_role": malformed_role_case(),
        "success": success_case(),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect-rate-limit-retry", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    if args.expect_rate_limit_retry:
        observed = status_case(429)
        if observed["exact"] and observed["attempts"] > 1:
            print(f"retried:{observed['attempts']}")
            return 0
        print(
            "negative-control: "
            f"type={observed['type']} attempts={observed['attempts']}"
        )
        return 1
    if args.report:
        print(json.dumps(collect(), sort_keys=True))
        return 0
    parser.error("choose --report or --expect-rate-limit-retry")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
