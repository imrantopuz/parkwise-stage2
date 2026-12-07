import argparse
import asyncio
import importlib.util

import httpx

from tests.conftest import ROOT

_spec = importlib.util.spec_from_file_location("loadtest", ROOT / "scripts" / "loadtest.py")
loadtest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(loadtest)


def test_percentile_interpolates():
    assert loadtest.pct([10, 20, 30, 40], 50) == 25
    assert loadtest.pct([7], 95) == 7


def test_load_run_counts_requests_and_errors(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode()
        if "camper" in body:
            return httpx.Response(200, json={"answer": "x", "llm_error": "LLM down"})
        return httpx.Response(200, json={"answer": "ok", "llm_error": None})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(loadtest.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    args = argparse.Namespace(url="http://api", users=3, requests=8, provider=None)
    summary = asyncio.run(loadtest.main_async(args))
    assert summary["requests"] == 8 and summary["users"] == 3
    assert summary["errors"] == 1  # QUESTIONS[5] mentions a camper van
    assert summary["latency_ms"]["p95"] >= summary["latency_ms"]["p50"] > 0
