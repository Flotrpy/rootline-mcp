"""End to end over Streamable HTTP, the way Claude talks to the deployed connector."""

from __future__ import annotations

import json

import httpx
import pytest
from starlette.testclient import TestClient

from rootline_mcp.catalog import MODELS
from rootline_mcp.config import Settings
from rootline_mcp.runner import GitHubBackend, MockBackend, RunError, RunRequest

HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _rpc(client: TestClient, path: str, method: str, params: dict | None = None, i: int = 1):
    body = {"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}
    return client.post(path, headers=HEADERS, content=json.dumps(body))


INIT = {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": {"name": "test", "version": "0"},
}


@pytest.fixture()
def app(monkeypatch, mock_root):
    import rootline_mcp.mock as mock

    monkeypatch.setattr(mock, "mock_dir", lambda: mock_root)
    from rootline_mcp.server import http_app

    return http_app(Settings(mock=True, mcp_token="s3cret", allowed_hosts=("testserver",)))


def test_token_gate(app):
    with TestClient(app) as c:
        assert c.get("/healthz").json()["ok"] is True
        assert _rpc(c, "/mcp", "initialize", INIT).status_code == 404
        assert _rpc(c, "/wrong/mcp", "initialize", INIT).status_code == 404
        assert _rpc(c, "/s3cret/mcp", "initialize", INIT).status_code == 200
        ok = c.post(
            "/mcp",
            headers={**HEADERS, "Authorization": "Bearer s3cret"},
            content=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INIT}),
        )
        assert ok.status_code == 200


def test_list_and_call_tools(app):
    with TestClient(app) as c:
        _rpc(c, "/s3cret/mcp", "initialize", INIT)
        tools = _rpc(c, "/s3cret/mcp", "tools/list", i=2).json()["result"]["tools"]
        names = {t["name"] for t in tools}
        assert names == {
            "rootline_overview",
            "rootline_list_models",
            "rootline_start_run",
            "rootline_run_status",
            "rootline_list_failures",
            "rootline_merge_results",
            "rootline_score_summary",
            "rootline_compare_models",
            "rootline_condition_effect",
            "rootline_layer_gap",
            "rootline_hardest_snapshots",
            "rootline_snapshot_brief",
            "rootline_calibration",
            "rootline_blame_map",
            "rootline_fault_breakdown",
            "rootline_evidence_check",
            "rootline_progress_history",
            "rootline_cost_speed",
            "rootline_actions",
            "rootline_perturbation_effect",
            "rootline_show_cases",
        }
        assert all(t.get("description") for t in tools)
        res = _rpc(
            c,
            "/s3cret/mcp",
            "tools/call",
            {"name": "rootline_score_summary", "arguments": {"conditions": ["combined"]}},
            3,
        ).json()
        rows = res["result"]["structuredContent"]["rows"]
        assert len(rows) == 3
        bad = _rpc(
            c,
            "/s3cret/mcp",
            "tools/call",
            {
                "name": "rootline_compare_models",
                "arguments": {"model_a": "nobody@x", "model_b": "gpt-oss-120b@groq"},
            },
            4,
        ).json()
        assert bad["result"]["isError"] is True


def test_github_backend_dispatch_and_status():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.content))
        assert request.headers["Authorization"] == "Bearer tok"
        if request.method == "POST":
            return httpx.Response(204)
        return httpx.Response(
            200,
            json={
                "workflow_runs": [
                    {
                        "id": 9,
                        "status": "queued",
                        "conclusion": None,
                        "display_title": "score",
                        "created_at": "2999-01-01T00:00:00Z",
                        "updated_at": None,
                        "html_url": "https://github.com/Flotrpy/RootLine/actions/runs/9",
                    }
                ]
            },
        )

    gh = GitHubBackend(
        "Flotrpy/RootLine",
        "rootline-score.yml",
        "main",
        "tok",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda s: None,
    )
    out = gh.start(RunRequest(MODELS["gpt-oss-120b@groq"], max_wait_s=600))
    assert out["run"]["id"] == 9
    method, path, body = seen[0]
    assert path.endswith("/actions/workflows/rootline-score.yml/dispatches")
    assert json.loads(body)["inputs"] == {"model": "gpt-oss-120b@groq", "max_wait": "600"}
    with pytest.raises(RunError, match="Ollama"):
        gh.start(RunRequest(MODELS["gemma3-4b-q4@ollama"]))
    with pytest.raises(RunError, match="every snapshot"):
        gh.start(RunRequest(MODELS["gpt-oss-120b@groq"], conditions=("logs",)))
    # p1 used to be dropped silently, which scored p0 instead.
    with pytest.raises(RunError, match="rootline-partial-runs.patch"):
        gh.start(RunRequest(MODELS["gpt-oss-120b@groq"], perturbation="p1"))
    gh.partial = True
    gh.start(
        RunRequest(
            MODELS["gpt-oss-120b@groq"],
            perturbation="p1",
            conditions=("logs", "combined"),
            incidents=("paymentFailure-r1",),
        )
    )
    assert json.loads(seen[-2][2])["inputs"] == {
        "model": "gpt-oss-120b@groq",
        "max_wait": "900",
        "perturbation": "p1",
        "conditions": "logs combined",
        "incidents": "paymentFailure-r1",
    }


def test_partial_patch_matches_connector():
    """The patch for the Rootline repo adds exactly the inputs the connector sends."""
    from pathlib import Path

    patch = (Path(__file__).parents[1] / "patches" / "rootline-partial-runs.patch").read_text()
    for name in ("perturbation:", "conditions:", "incidents:"):
        assert f"+      {name}" in patch
    for flag in ("--perturb", "--conditions", "--incidents"):
        assert f'"{flag}"' in patch
    assert "grep -Eq '^[A-Za-z]+-r[0-9]+$'" in patch


def test_mock_backend_validates():
    with pytest.raises(RunError):
        MockBackend().start(RunRequest(MODELS["gpt-oss-120b@groq"], perturbation="p9"))


def test_resources_and_prompt(app):
    with TestClient(app) as c:
        _rpc(c, "/s3cret/mcp", "initialize", INIT)
        res = _rpc(c, "/s3cret/mcp", "resources/list", i=2).json()["result"]["resources"]
        assert {r["uri"] for r in res} == {"rootline://catalog/faults", "rootline://results/latest"}
        cat = _rpc(c, "/s3cret/mcp", "resources/read", {"uri": "rootline://catalog/faults"}, 3)
        body = json.loads(cat.json()["result"]["contents"][0]["text"])
        faults = {f["fault"]: f for f in body["faults"]}
        assert faults["toxiLatency"]["link"] == "checkout -> payment"
        assert faults["hwWifiOutage"]["group"] == "hardware"
        assert faults["paymentFailure"]["link"] is None
        latest = _rpc(c, "/s3cret/mcp", "resources/read", {"uri": "rootline://results/latest"}, 4)
        text = latest.json()["result"]["contents"][0]["text"]
        assert text.startswith("# Rootline results") and "| Model | Condition |" in text
        prompts = _rpc(c, "/s3cret/mcp", "prompts/list", i=5).json()["result"]["prompts"]
        assert [p["name"] for p in prompts] == ["weekly_benchmark_report"]
        got = _rpc(
            c,
            "/s3cret/mcp",
            "prompts/get",
            {"name": "weekly_benchmark_report", "arguments": {"focus_model": "gpt-oss-120b@groq"}},
            6,
        ).json()["result"]["messages"][0]["content"]["text"]
        assert "rootline_score_summary" in got and "gpt-oss-120b@groq" in got


def test_status_page_is_behind_the_token(app):
    with TestClient(app) as c:
        assert c.get("/status").status_code == 404
        page = c.get("/s3cret/status")
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        html = page.text
        assert "Rootline status" in html and "mock (made-up data)" in html
        assert "gpt-oss-120b@groq" in html and "<script" not in html
        assert "Warm-up:" in html
        bearer = c.get("/status", headers={"Authorization": "Bearer s3cret"})
        assert bearer.status_code == 200
