"""The MCP server: tool definitions, endpoint protection and the HTTP app."""

from __future__ import annotations

import hmac
import json
import threading
from html import escape
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from rootline_mcp import __version__
from rootline_mcp.config import Settings
from rootline_mcp.runner import build_backend
from rootline_mcp.store import build_store
from rootline_mcp.tools import ToolError, Tools

INSTRUCTIONS = """\
Rootline is a benchmark of free AI models diagnosing microservice failures: 42 frozen
incident snapshots x 4 evidence conditions (metrics, traces, logs, combined), each answer
scored top-1/top-3 (right service and category), layer, evidence validity and calibration.
Start with rootline_overview. Before start_run with confirm=true, show the person the plan
from a confirm=false call. Runs use free-tier API quota only. Report numbers with their
sample size; 42 snapshots is small, so prefer compare_models' paired test to eyeballing.
"""

READ = ToolAnnotations(read_only_hint=True, open_world_hint=True)
Model = Annotated[
    str, Field(description="Model id, e.g. gpt-oss-120b@groq (see rootline_list_models)")
]
Condition = Annotated[
    str, Field(description="Evidence condition: metrics, traces, logs or combined")
]


def _call(fn, *args, **kwargs) -> dict[str, Any]:
    try:
        return fn(*args, **kwargs)
    except ToolError as e:
        raise ValueError(str(e)) from None  # surfaces as a clean tool error


def build_server(settings: Settings, runs_allowed: bool, tools: Tools | None = None) -> MCPServer:
    t = tools or Tools(settings, build_store(settings), build_backend(settings), runs_allowed)
    mcp = MCPServer(
        name="rootline", title="Rootline benchmark", version=__version__, instructions=INSTRUCTIONS
    )

    @mcp.resource(
        "rootline://catalog/faults",
        name="fault_catalog",
        title="Rootline fault catalog",
        description="Every injected fault, its group and the link it breaks, plus the conditions.",
        mime_type="application/json",
    )
    def fault_catalog_resource() -> str:
        return json.dumps(t.fault_catalog(), indent=2)

    @mcp.resource(
        "rootline://results/latest",
        name="latest_results",
        title="Latest Rootline results",
        description="The current scores table per model and condition, as Markdown.",
        mime_type="text/markdown",
    )
    def latest_results_resource() -> str:
        return t.latest_results()

    @mcp.prompt(
        name="weekly_benchmark_report",
        title="Weekly benchmark report",
        description="Write a short report on where the Rootline benchmark stands this week.",
    )
    def weekly_benchmark_report(focus_model: str = "") -> str:
        focus = (
            f" Give {focus_model} its own short section, using rootline_condition_effect and "
            f"rootline_calibration for it."
            if focus_model
            else ""
        )
        return (
            "Write a short weekly report on the Rootline benchmark. Call rootline_overview for "
            "progress, rootline_score_summary with format=markdown for the scores table, and "
            "rootline_compare_models for the two best models on the combined condition. Add "
            "rootline_layer_gap and rootline_hardest_snapshots for what is still hard. Quote "
            "every rate with its number of runs, call a difference real only when its test says "
            "p < 0.05, and say plainly which models are still partial." + focus
        )

    @mcp.tool(name="rootline_overview", annotations=READ)
    def overview() -> dict[str, Any]:
        """What this connector can see: result files, runs per model, queue progress and whether
        it can start runs. Call this first."""
        return _call(t.overview)

    @mcp.tool(name="rootline_list_models", annotations=READ)
    def list_models() -> dict[str, Any]:
        """Every model the harness knows, where it runs (free cloud API or Ollama on your
        computer), its free-tier jobs per day, runs already scored and days needed to finish."""
        return _call(t.list_models)

    @mcp.tool(
        name="rootline_start_run",
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
        ),
    )
    def start_run(
        model: Model,
        confirm: Annotated[
            bool, Field(description="false = show the plan only; true = start it")
        ] = False,
        perturbation: Annotated[
            str, Field(description="p0 (original names) or p1 (anonymised)")
        ] = "p0",
        max_wait_s: Annotated[
            int,
            Field(
                description="Stop for the day rather than wait longer than this for a rate limit",
                ge=0,
                le=3600,
            ),
        ] = 900,
        conditions: Annotated[
            list[str] | None, Field(description="Local runs only: subset of conditions")
        ] = None,
        incidents: Annotated[
            list[str] | None, Field(description="Local runs only: subset of snapshot ids")
        ] = None,
    ) -> dict[str, Any]:
        """Plan or start a scoring run for one model. Without confirm it only returns the plan:
        jobs left, free jobs per day and estimated days. With confirm=true it starts the run
        (GitHub Actions or this computer). The queue resumes, so starting twice never
        double-scores a snapshot."""
        return _call(t.start_run, model, confirm, perturbation, max_wait_s, conditions, incidents)

    @mcp.tool(name="rootline_run_status", annotations=READ)
    def run_status(
        model: Annotated[str | None, Field(description="Only this model")] = None,
        limit: Annotated[int, Field(ge=1, le=20)] = 5,
    ) -> dict[str, Any]:
        """Progress of each job queue (done, pending, failed, percent, days left at the free
        cap, last activity in Eastern time) and the latest runs with their links."""
        return _call(t.run_status, model, limit)

    @mcp.tool(name="rootline_list_failures", annotations=READ)
    def list_failures(
        model: Annotated[str | None, Field(description="Only this model")] = None,
        limit: Annotated[int, Field(ge=1, le=50)] = 20,
    ) -> dict[str, Any]:
        """Failed jobs grouped by error (rate limits, timeouts, provider errors) with examples,
        plus how many answers failed to parse."""
        return _call(t.list_failures, model, limit)

    @mcp.tool(
        name="rootline_merge_results",
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
        ),
    )
    def merge_results(
        write: Annotated[
            bool, Field(description="Also write the merged runs.parquet to the working dataset")
        ] = False,
    ) -> dict[str, Any]:
        """Check and merge per-provider exports: duplicate or conflicting run ids, queue done
        count vs export rows, missing snapshot x condition cells per model and unparsed
        answers. With write=true it saves runs.parquet to the private working dataset (never
        the public release); it refuses if any run id conflicts."""
        return _call(t.merge_results, write)

    @mcp.tool(name="rootline_score_summary", annotations=READ)
    def score_summary(
        models: Annotated[list[str] | None, Field(description="Model ids; default all")] = None,
        conditions: Annotated[
            list[str] | None, Field(description="Conditions; default all")
        ] = None,
        group_by: Annotated[
            list[str] | None,
            Field(
                description="Any of model, condition, fault, group, perturbation, incident; default model + condition"
            ),
        ] = None,
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[str, Field(description="all, published, work or local")] = "all",
        link_rule: Annotated[
            str,
            Field(
                description="official (pre-registered: the downstream end of a broken link) or either_end (exploratory: either end of the link counts, p0 only)"
            ),
        ] = "official",
        format: Annotated[
            str,
            Field(
                description="json, markdown to add a table ready to paste, or csv to add a "
                "spreadsheet-ready text"
            ),
        ] = "json",
    ) -> dict[str, Any]:
        """Scores table: top-1 with a 95% bootstrap interval, top-3, layer accuracy, evidence
        validity, parse rate, mean confidence and healthy false alarms, grouped as asked.
        group_by=["model","group"] splits application vs network vs hardware faults.
        link_rule="either_end" gives the README's exploratory link-fault rescoring."""
        return _call(
            t.score_summary, models, conditions, group_by, perturbation, source, link_rule, format
        )

    @mcp.tool(name="rootline_compare_models", annotations=READ)
    def compare_models(
        model_a: Model,
        model_b: Model,
        condition: Condition = "combined",
        metric: Annotated[str, Field(description="top1, top3, layer_ok or parsed_ok")] = "top1",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        format: Annotated[
            str, Field(description="json, or markdown to add a table ready to paste")
        ] = "json",
    ) -> dict[str, Any]:
        """Paired comparison of two models on the same snapshots: both right, only one right,
        both wrong, and McNemar's exact test, with example snapshots where they differ."""
        return _call(t.compare_models, model_a, model_b, condition, metric, perturbation, format)

    @mcp.tool(name="rootline_condition_effect", annotations=READ)
    def condition_effect(
        model: Model,
        metric: Annotated[str, Field(description="top1, top3, layer_ok or parsed_ok")] = "top1",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """Does giving the model all evidence help? Compares the combined condition with each
        single signal (metrics, traces, logs) on the same snapshots, names the best single
        signal and tests combined vs it with McNemar's exact test (the paper's RQ1)."""
        return _call(t.condition_effect, model, metric, perturbation, source)

    @mcp.tool(name="rootline_layer_gap", annotations=READ)
    def layer_gap(
        model: Model,
        condition: Annotated[
            str, Field(description="metrics, traces, logs, combined, or all to pool them")
        ] = "combined",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """Is the model worse at placing network faults in the right layer? Layer accuracy
        (with 95% intervals) for application, network and hardware faults, and Fisher's exact
        test for network (hardware included, as in the paper's RQ2) vs application."""
        return _call(t.layer_gap, model, condition, perturbation, source)

    @mcp.tool(name="rootline_hardest_snapshots", annotations=READ)
    def hardest_snapshots(
        metric: Annotated[str, Field(description="top1, top3 or layer_ok")] = "top1",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
        limit: Annotated[int, Field(ge=1, le=42)] = 10,
    ) -> dict[str, Any]:
        """Which snapshots trip models up? Ranks snapshots by the share of model x condition
        runs that got them right, with their fault and group, plus how many no run got right."""
        return _call(t.hardest_snapshots, metric, perturbation, source, limit)

    @mcp.tool(name="rootline_snapshot_brief", annotations=READ)
    def snapshot_brief(
        incident: Annotated[
            str, Field(description="Snapshot id, e.g. one from rootline_hardest_snapshots")
        ],
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """Everything about one snapshot: its fault and group, and for each model and condition
        whether it got the service right (top-1, top-3), the layer right, and what it blamed."""
        return _call(t.snapshot_brief, incident, perturbation, source)

    @mcp.tool(name="rootline_calibration", annotations=READ)
    def calibration(
        model: Model,
        condition: Annotated[
            str, Field(description="metrics, traces, logs, combined, or all to pool them")
        ] = "combined",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
        bins: Annotated[int, Field(ge=2, le=10)] = 5,
    ) -> dict[str, Any]:
        """Is the model's stated confidence trustworthy? Bins answers by confidence and shows
        top-1 accuracy per bin, overall overconfidence and expected calibration error."""
        return _call(t.calibration, model, condition, perturbation, source, bins)

    @mcp.tool(name="rootline_blame_map", annotations=READ)
    def blame_map(
        model: Model,
        condition: Annotated[
            str, Field(description="metrics, traces, logs, combined, or all to pool them")
        ] = "combined",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
        top: Annotated[int, Field(ge=1, le=10)] = 3,
    ) -> dict[str, Any]:
        """What does the model blame for each fault? For every fault type, the service and
        category its top hypothesis named most often (or abstained / unreadable), with shares."""
        return _call(t.blame_map, model, condition, perturbation, source, top)

    @mcp.tool(name="rootline_fault_breakdown", annotations=READ)
    def fault_breakdown(
        model: Model,
        metric: Annotated[str, Field(description="top1, top3 or layer_ok")] = "top1",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """Which faults does the model get, and which never? Hit rate per fault type with run
        counts and a per-condition split, worst first."""
        return _call(t.fault_breakdown, model, metric, perturbation, source)

    @mcp.tool(name="rootline_evidence_check", annotations=READ)
    def evidence_check(
        model: Model,
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """Does the model cite the right evidence? Share of cited IDs that belong to the true
        root-cause service, overall and by condition, split by whether the top answer was right."""
        return _call(t.evidence_check, model, perturbation, source)

    @mcp.tool(name="rootline_progress_history", annotations=READ)
    def progress_history(
        model: Annotated[
            str | None, Field(description="Only this model id; all if left out")
        ] = None,
        days: Annotated[int, Field(description="How many days back, 1 to 90")] = 14,
    ) -> dict[str, Any]:
        """Are the daily runs keeping pace? Jobs finished per day from the queues, the average
        pace, days left at that pace, and whether a queue has stalled."""
        return _call(t.progress_history, model, days)

    @mcp.tool(name="rootline_cost_speed", annotations=READ)
    def cost_speed(
        models: Annotated[
            list[str] | None, Field(description="Only these model ids; all if left out")
        ] = None,
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """What does a run cost? Mean prompt and answer tokens and median and p90 latency per
        model and condition, plus how many runs a day each free tier's daily caps allow."""
        return _call(t.cost_speed, models, perturbation, source)

    @mcp.tool(name="rootline_actions", annotations=READ)
    def actions(
        model: Model,
        condition: Annotated[
            str, Field(description="metrics, traces, logs, combined, or all to pool them")
        ] = "combined",
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """Would the model's fix help? Which remediation actions it picks and how often each
        acts on the right layer for the true fault, overall and per fault group."""
        return _call(t.actions, model, condition, perturbation, source)

    @mcp.tool(name="rootline_perturbation_effect", annotations=READ)
    def perturbation_effect(
        model: Model,
        metric: Annotated[str, Field(description="top1, top3, layer_ok or parsed_ok")] = "top1",
        condition: Annotated[
            str, Field(description="metrics, traces, logs, combined, or all to pool them")
        ] = "combined",
        source: Annotated[
            str, Field(description="all, published or work (private working results)")
        ] = "all",
    ) -> dict[str, Any]:
        """Does the model lean on service names? Compares p0 (real names) with p1 (anonymised
        names) on the same snapshots with McNemar's exact test (groundwork for RQ3)."""
        return _call(t.perturbation_effect, model, metric, condition, source)

    @mcp.tool(name="rootline_show_cases", annotations=READ)
    def show_cases(
        model: Model,
        condition: Condition = "combined",
        kind: Annotated[
            str,
            Field(
                description="wrong, right, unparsed, overconfident (wrong with confidence >= 0.8) or false_alarm (fault claimed on a healthy snapshot)"
            ),
        ] = "wrong",
        fault: Annotated[
            str | None, Field(description="Only this fault type, e.g. toxiLatency")
        ] = None,
        limit: Annotated[int, Field(ge=1, le=20)] = 5,
        include_raw: Annotated[
            bool, Field(description="Include the model's raw answer (long)")
        ] = False,
        perturbation: Annotated[str, Field(description="p0 or p1")] = "p0",
    ) -> dict[str, Any]:
        """Concrete answers to look at: what the model blamed (service, category, confidence,
        evidence cited, action) next to the true fault, filtered by kind and fault."""
        return _call(t.show_cases, model, condition, kind, fault, limit, include_raw, perturbation)

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "version": __version__})

    @mcp.custom_route("/status", methods=["GET"])
    async def status(_: Request) -> HTMLResponse:
        try:
            st = t.status()
        except ToolError as e:
            return HTMLResponse(f"<p>Could not read status: {escape(str(e))}</p>", 503)
        return HTMLResponse(_status_html(st))

    @mcp.custom_route("/", methods=["GET"])
    async def root(_: Request) -> PlainTextResponse:
        return PlainTextResponse(
            "Rootline MCP connector. The MCP endpoint is /mcp (or /<token>/mcp);"
            " a status page is at /status (or /<token>/status)."
        )

    return mcp


def _warm_line(w: dict[str, Any] | None) -> str:
    if not w:
        return ""
    if w["state"] == "done":
        return f"Warm-up: done in {escape(str(w['seconds']))} s<br>\n"
    if w["state"] == "failed":
        return f"Warm-up failed: {escape(str(w.get('error', '')))}<br>\n"
    return "Warm-up: still loading<br>\n"


def _status_html(st: dict[str, Any]) -> str:
    """A small page: no scripts, no outside requests, refreshes itself every minute."""

    def row(cells: list[Any]) -> str:
        return "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in cells) + "</tr>"

    queues = "".join(
        row([q["model"], f"{q['done']} of {q['total']}", f"{q['percent_done']}%", q["failed"]])
        for q in st["queues"]
    ) or row(["No queues found", "", "", ""])
    runs = "".join(row([r["model"], r["runs"]]) for r in st["scored_runs"]) or row(
        ["No scored runs yet", ""]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60"><title>Rootline status</title>
<style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem;
color:#1b1b1b;background:#fff}}
@media (prefers-color-scheme:dark){{body{{color:#e8e8e8;background:#161616}}td,th{{border-color:#333}}}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}}
td,th{{border-bottom:1px solid #ddd;padding:.35rem .5rem;text-align:left}}
small{{opacity:.7}}
</style></head><body>
<h1>Rootline status</h1>
<p>Version {escape(st["version"])} &middot; {escape(st["mode"])}<br>
Newest queue update: {escape(str(st["last_data_update"] or "none yet"))}<br>
{_warm_line(st.get("warm_up"))}<small>Checked {escape(str(st["checked_at"]))}; refreshes every minute.</small></p>
<h2>Queue progress</h2>
<table><tr><th>Model</th><th>Done</th><th>Progress</th><th>Failed</th></tr>{queues}</table>
<h2>Scored runs</h2>
<table><tr><th>Model</th><th>Runs</th></tr>{runs}</table>
</body></html>"""


class TokenGate:
    """Protects the MCP endpoint with a shared secret.

    Accepted: /<token>/mcp (for clients that can only take a URL, like Claude's custom
    connectors) or an Authorization: Bearer <token> header. /status (queue progress of
    private runs) goes through the same gate, as /<token>/status. /healthz and / stay open.
    """

    def __init__(self, app: ASGIApp, token: str | None) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self.token:
            await self.app(scope, receive, send)
            return
        path: str = scope.get("path", "")
        if path in ("/", "/healthz"):
            await self.app(scope, receive, send)
            return
        prefix = f"/{self.token}"
        if (
            path == f"{prefix}/mcp"
            or path.startswith(f"{prefix}/mcp/")
            or path == f"{prefix}/status"
        ):
            scope = dict(scope, path=path[len(prefix) :], raw_path=path[len(prefix) :].encode())
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        auth = headers.get(b"authorization", b"").decode()
        if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:], self.token):
            await self.app(scope, receive, send)
            return
        resp = JSONResponse({"error": "not found"}, status_code=404)
        await resp(scope, receive, send)


def http_app(settings: Settings) -> ASGIApp:
    runs_allowed = settings.mock or bool(settings.mcp_token) or settings.allow_unauthenticated_runs
    tools = Tools(settings, build_store(settings), build_backend(settings), runs_allowed)
    if settings.warm_up:
        # In the background: the port opens at once, and the first calls find the data
        # already downloaded instead of fetching it from Hugging Face themselves.
        tools.warm = {"state": "running"}
        threading.Thread(target=tools.warm_up, name="rootline-warm-up", daemon=True).start()
    server = build_server(settings, runs_allowed, tools)
    hosts = ["localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*", *settings.allowed_hosts]
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=["https://claude.ai", "http://localhost:*", "http://127.0.0.1:*"],
    )
    app = server.streamable_http_app(
        stateless_http=True, json_response=True, transport_security=security, host="0.0.0.0"
    )
    return TokenGate(app, settings.mcp_token)
