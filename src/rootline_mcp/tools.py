"""What each MCP tool does, kept apart from the MCP plumbing so it is easy to test."""

from __future__ import annotations

import csv
import io
import os
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

from rootline_mcp import __version__, outputs, stats
from rootline_mcp.catalog import (
    CONDITIONS,
    EDGES,
    FAULTS,
    HW_FAULTS,
    LIMITS,
    MODELS,
    estimate_days,
    fault_of,
    get_model,
    group_of,
    jobs_per_day,
)
from rootline_mcp.config import Settings
from rootline_mcp.runner import Backend, RunError, RunRequest
from rootline_mcp.store import RUN_COLUMNS, Store

SCORED = ("parsed_ok", "top1", "top3", "layer_ok", "raw_output")
GROUP_KEYS = {
    "model": "model_id",
    "condition": "condition",
    "fault": "fault",
    "group": "fault_group",
    "perturbation": "perturbation",
    "incident": "incident_id",
}
CASE_KINDS = ("wrong", "right", "unparsed", "overconfident", "false_alarm")


class ToolError(Exception):
    """A problem the person can fix; shown as the tool's error message."""


def _tz() -> ZoneInfo:
    return ZoneInfo(os.environ.get("ROOTLINE_TZ", "America/New_York"))


def _local_time(ts: float | str | None) -> str | None:
    if ts is None:
        return None
    if isinstance(ts, str):
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            return ts
    else:
        dt = datetime.fromtimestamp(ts, UTC)
    return dt.astimezone(_tz()).strftime("%a %b %d, %I:%M %p %Z")


def _with_facets(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col("incident_id").map_elements(fault_of, return_dtype=pl.String).alias("fault"),
    ).with_columns(
        pl.col("fault").map_elements(group_of, return_dtype=pl.String).alias("fault_group"),
    )


def _bools(series: pl.Series) -> list[bool]:
    return [bool(x) for x in series.fill_null(False).to_list()]


def _rescore_either_end(df: pl.DataFrame) -> pl.DataFrame:
    """top1/top3 under the either-end rule for link faults; other faults unchanged.

    Only answers the harness parsed (parsed_ok) can gain, so an answer that breaks the
    response contract stays an abstention, as under the official rule.
    """

    def hit(k: int) -> pl.Expr:
        return pl.struct("raw_output", "fault", "parsed_ok").map_elements(
            lambda r: bool(
                r["parsed_ok"]
                and r["fault"] in EDGES
                and outputs.names_edge_end(r["raw_output"], *EDGES[r["fault"]], k)
            ),
            return_dtype=pl.Boolean,
        )

    return df.with_columns(
        (pl.col("top1").fill_null(False) | hit(1)).alias("top1"),
        (pl.col("top3").fill_null(False) | hit(3)).alias("top3"),
    )


# Which layer each remediation action acts on (RootLine harness schema), and the layer each
# fault group lives in (hardware-arm faults show up as network trouble).
ACTION_LAYER: dict[str, str] = {
    "restart": "application",
    "disable_feature": "application",
    "clear_network_fault": "network",
    "no_action": "none",
}
GROUP_LAYER: dict[str, str] = {
    "application": "application",
    "network": "network",
    "hardware": "network",
    "healthy": "none",
}


def _md_cell(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v * 100:.1f}%" if 0 <= v <= 1 else f"{v:g}"
    if isinstance(v, (tuple, list)) and len(v) == 2:
        return f"{_md_cell(v[0])} to {_md_cell(v[1])}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    """A GitHub-flavoured Markdown table, rates shown as percentages."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _check_format(fmt: str, allowed: tuple[str, ...] = ("json", "markdown")) -> None:
    if fmt not in allowed:
        raise ToolError(f"format must be {', '.join(allowed[:-1])} or {allowed[-1]}")


def _csv_text(rows: list[dict[str, Any]]) -> str:
    """CSV with one column per field; an interval becomes _low and _high columns."""
    flat = []
    for r in rows:
        f: dict[str, Any] = {}
        for k, v in r.items():
            if k.endswith("_95ci"):
                lo, hi = v if v else (None, None)
                f[f"{k}_low"], f[f"{k}_high"] = lo, hi
            else:
                f[k] = v
        flat.append(f)
    buf = io.StringIO()
    if flat:
        w = csv.DictWriter(buf, fieldnames=list(flat[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(flat)
    return buf.getvalue()


@dataclass
class Tools:
    settings: Settings
    store: Store
    backend: Backend
    runs_allowed: bool = True
    warm: dict[str, Any] | None = None

    # --- helpers -------------------------------------------------------------

    def _runs(self, source: str = "all") -> pl.DataFrame:
        try:
            df = self.store.runs(source)
        except (RuntimeError, ValueError) as e:
            raise ToolError(str(e)) from e
        return _with_facets(df) if df.height else df

    def _filter(
        self,
        df: pl.DataFrame,
        models: list[str] | None = None,
        conditions: list[str] | None = None,
        perturbation: str | None = "p0",
    ) -> pl.DataFrame:
        if models:
            unknown = sorted(set(models) - set(df["model_id"].unique().to_list()))
            if unknown:
                have = sorted(df["model_id"].unique().to_list())
                raise ToolError(f"no results for {unknown}; results exist for {have}")
            df = df.filter(pl.col("model_id").is_in(models))
        if conditions:
            bad = [c for c in conditions if c not in CONDITIONS]
            if bad:
                raise ToolError(f"unknown conditions {bad}; use {list(CONDITIONS)}")
            df = df.filter(pl.col("condition").is_in(conditions))
        if perturbation:
            df = df.filter(pl.col("perturbation") == perturbation)
        return df

    def _known_incidents(self, df: pl.DataFrame | None = None) -> list[str]:
        df = self._runs() if df is None else df
        return sorted(df["incident_id"].unique().to_list()) if df.height else []

    # --- tools ---------------------------------------------------------------

    def overview(self) -> dict[str, Any]:
        files = []
        for f in self.store.run_files():
            try:
                n = self.store.read_runs(f).height
            except Exception as e:
                n = f"unreadable: {e}"
            files.append({"source": f.source, "file": f.name, "rows": n})
        df = self._runs()
        by_model = (
            df.group_by("model_id")
            .agg(pl.len().alias("runs"), pl.col("condition").n_unique().alias("conditions"))
            .sort("model_id")
            .to_dicts()
            if df.height
            else []
        )
        return {
            "setup": self.settings.describe(),
            "can_start_runs": self.runs_allowed and self.backend.name != "none",
            "result_files": files,
            "runs_by_model": by_model,
            "snapshots_seen": len(self._known_incidents(df)),
            "queues": self.run_status()["queues"],
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def list_models(self) -> dict[str, Any]:
        df = self._runs()
        incidents = self._known_incidents(df) or [f"x-r{i}" for i in range(42)]
        sweep = len(incidents) * len(CONDITIONS)
        done = Counter(df["model_id"].to_list()) if df.height else Counter()
        out = []
        for m in MODELS.values():
            out.append(
                {
                    "model": m.id,
                    "provider": m.provider,
                    "tier": m.tier,
                    "runs_on": "your computer (Ollama)"
                    if m.runs_on == "local"
                    else "free cloud API",
                    "free_jobs_per_day": jobs_per_day(m),
                    "runs_in_results": done.get(m.id, 0),
                    "full_sweep_jobs": sweep,
                    "days_for_remaining": estimate_days(m, max(0, sweep - done.get(m.id, 0))),
                }
            )
        return {"models": out, "conditions": list(CONDITIONS)}

    def start_run(
        self,
        model: str,
        confirm: bool = False,
        perturbation: str = "p0",
        max_wait_s: int = 900,
        conditions: list[str] | None = None,
        incidents: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            m = get_model(model)
        except ValueError as e:
            raise ToolError(str(e)) from e
        req = RunRequest(
            m, perturbation, max_wait_s, tuple(conditions or ()), tuple(incidents or ())
        )
        try:
            req.validate()
        except RunError as e:
            raise ToolError(str(e)) from e
        df = self._runs()
        incs = list(incidents or self._known_incidents(df))
        conds = list(conditions or CONDITIONS)
        have = set()
        if df.height:
            mine = df.filter(
                (pl.col("model_id") == m.id) & (pl.col("perturbation") == perturbation)
            )
            have = set(zip(mine["incident_id"].to_list(), mine["condition"].to_list(), strict=True))
        todo = [(i, c) for i in incs for c in conds if (i, c) not in have]
        plan = {
            "model": m.id,
            "backend": self.backend.name,
            "jobs_already_done": len(incs) * len(conds) - len(todo),
            "jobs_to_run": len(todo),
            "free_jobs_per_day": jobs_per_day(m),
            "estimated_days": estimate_days(m, len(todo)),
            "what_happens": (
                "GitHub Actions runs scripts/score_daily.py for this model: it resumes the queue from"
                " the private Hugging Face working dataset, scores until the free daily cap would"
                " make it wait longer than max_wait_s, then uploads the queue and runs export."
                if self.backend.name == "github"
                else "Pretend run (mock mode): nothing is scored."
                if self.backend.name == "mock"
                else "The harness runs enqueue, work and export on this computer."
            ),
            "cost": "Free-tier API quota only; no paid calls.",
        }
        if not confirm:
            return {
                "plan": plan,
                "started": False,
                "next": "Call again with confirm=true to start.",
            }
        if not self.runs_allowed:
            raise ToolError(
                "Starting runs is switched off on this endpoint because it has no ROOTLINE_MCP_TOKEN."
                " Set one (and use the URL with the token) to allow it."
            )
        if not todo:
            return {"plan": plan, "started": False, "next": "Nothing left to run for this model."}
        try:
            result = self.backend.start(req)
        except RunError as e:
            raise ToolError(str(e)) from e
        return {"plan": plan, **result}

    def run_status(self, model: str | None = None, limit: int = 5) -> dict[str, Any]:
        queues = []
        for q in self.store.queues():
            for mid, c in sorted(q.counts.items()):
                if model and mid != model:
                    continue
                total = sum(c.values())
                left = c.get("pending", 0) + c.get("running", 0)
                eta = estimate_days(MODELS[mid], left) if mid in MODELS else None
                queues.append(
                    {
                        "queue": f"{q.source}:{q.name}",
                        "model": mid,
                        "done": c.get("done", 0),
                        "pending": c.get("pending", 0),
                        "running": c.get("running", 0),
                        "failed": c.get("failed", 0),
                        "total": total,
                        "percent_done": round(100 * c.get("done", 0) / total, 1) if total else 0,
                        "days_left_at_free_cap": eta,
                        "last_activity": _local_time(q.last_update),
                    }
                )
        try:
            recent = self.backend.recent(limit)
        except RunError as e:
            recent = [{"error": str(e)}]
        except Exception as e:
            recent = [{"error": f"could not read runs: {type(e).__name__}"}]
        for r in recent:
            for k in ("created_at", "updated_at"):
                if r.get(k):
                    r[k] = _local_time(r[k])
        return {"queues": queues, "recent_runs": recent, "backend": self.backend.name}

    def list_failures(self, model: str | None = None, limit: int = 20) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in self.store.queues():
            for f in q.failures:
                if model and f["model_id"] != model:
                    continue
                kind = str(f["error"]).split(":", 1)[0].strip() or "unknown"
                groups[kind].append(f)
        df = self._runs()
        unparsed = 0
        if df.height:
            sub = df.filter(~pl.col("parsed_ok").fill_null(False))
            if model:
                sub = sub.filter(pl.col("model_id") == model)
            unparsed = sub.height
        return {
            "failed_jobs": sum(len(v) for v in groups.values()),
            "by_error": [
                {
                    "error": k,
                    "count": len(v),
                    "examples": [x["key"] for x in v[:3]],
                    "first_message": str(v[0]["error"])[:240],
                }
                for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))
            ][:limit],
            "answers_that_failed_to_parse": unparsed,
            "hint": "Failed jobs stay in the queue; a retryable error is tried again on the next run.",
        }

    def merge_results(self, write: bool = False) -> dict[str, Any]:
        files = [f for f in self.store.run_files() if not f.merged]
        frames = {f: self.store.read_runs(f) for f in files}
        checks: list[str] = []
        per_file = []
        for f, d in frames.items():
            dup = d.height - d["run_id"].n_unique()
            per_file.append(
                {
                    "file": f"{f.source}:{f.name}",
                    "rows": d.height,
                    "models": sorted(d["model_id"].unique().to_list()),
                    "duplicate_ids": dup,
                }
            )
            if dup:
                checks.append(f"{f.name} repeats {dup} run_ids")
        conflicts: list[str] = []
        if len(frames) > 1:
            allrows = pl.concat(list(frames.values()), how="vertical_relaxed")
            dupes = allrows.filter(pl.col("run_id").is_duplicated())
            for rid, grp in dupes.group_by("run_id"):
                if grp.select(SCORED).unique().height > 1:
                    conflicts.append(str(rid[0]))
        if conflicts:
            checks.append(f"{len(conflicts)} run_ids differ between exports")
        # The queue must hold exactly what its export holds.
        queue_vs_export = []
        exports = {Path(f.name).stem.removeprefix("runs-"): d for f, d in frames.items()}
        for q in self.store.queues():
            prov = Path(q.name).stem.removeprefix("queue-")
            exp = exports.get(prov)
            rows = exp.height if exp is not None else 0
            same = rows == q.done_records
            queue_vs_export.append(
                {
                    "provider": prov,
                    "done_in_queue": q.done_records,
                    "rows_in_export": rows,
                    "match": same,
                }
            )
            if not same:
                checks.append(
                    f"{prov}: queue has {q.done_records} done jobs but the export has {rows} rows"
                    " (run export again)"
                )
        merged = self._runs()
        incidents = self._known_incidents(merged)
        completeness = []
        for mid in sorted(merged["model_id"].unique().to_list()) if merged.height else []:
            mine = merged.filter((pl.col("model_id") == mid) & (pl.col("perturbation") == "p0"))
            have = set(zip(mine["incident_id"].to_list(), mine["condition"].to_list(), strict=True))
            missing = [f"{i}|{c}" for i in incidents for c in CONDITIONS if (i, c) not in have]
            completeness.append(
                {
                    "model": mid,
                    "runs": mine.height,
                    "expected": len(incidents) * len(CONDITIONS),
                    "missing": len(missing),
                    "missing_examples": missing[:5],
                    "unparsed": int((~mine["parsed_ok"].fill_null(False)).sum()),
                }
            )
        result: dict[str, Any] = {
            "exports": per_file,
            "queue_vs_export": queue_vs_export,
            "conflicting_run_ids": conflicts[:10],
            "completeness": completeness,
            "merged_rows": merged.height,
            "problems": checks or ["none"],
            "written_to": None,
        }
        if write:
            if conflicts:
                raise ToolError(
                    "Not writing: some run_ids differ between exports. Fix those first."
                )
            target = next((f.source for f in files), None) or next(iter(self.store.sources))
            if target == "published":
                raise ToolError("Refusing to write into the public release dataset.")
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "runs.parquet"
                merged.select(RUN_COLUMNS).sort("run_id").write_parquet(out, compression="zstd")
                name = "runs/runs.parquet" if target == "local" else "runs.parquet"
                try:
                    result["written_to"] = self.store.source(target).upload(
                        out, name, f"merge: {merged.height} runs"
                    )
                except Exception as e:
                    raise ToolError(
                        f"could not write the merged file: {type(e).__name__}: {e}"
                    ) from e
        return result

    def score_summary(
        self,
        models: list[str] | None = None,
        conditions: list[str] | None = None,
        group_by: list[str] | None = None,
        perturbation: str = "p0",
        source: str = "all",
        link_rule: str = "official",
        format: str = "json",
    ) -> dict[str, Any]:
        _check_format(format, ("json", "markdown", "csv"))
        keys = group_by or ["model", "condition"]
        bad = [k for k in keys if k not in GROUP_KEYS]
        if bad:
            raise ToolError(f"can't group by {bad}; choose from {list(GROUP_KEYS)}")
        if link_rule not in ("official", "either_end"):
            raise ToolError("link_rule must be official or either_end")
        if link_rule == "either_end" and perturbation != "p0":
            raise ToolError("either_end needs real service names, so use perturbation p0")
        df = self._filter(self._runs(source), models, conditions, perturbation)
        if not df.height:
            return {"rows": [], "note": "No runs match."}
        if link_rule == "either_end":
            df = _rescore_either_end(df)
        cols = [GROUP_KEYS[k] for k in keys]
        rows = []
        for key, g in df.sort(cols).group_by(cols, maintain_order=True):
            top1 = _bools(g["top1"])
            healthy = g.filter(pl.col("fault") == "healthy")
            row = dict(zip(keys, key, strict=True))
            row.update(
                runs=g.height,
                top1=stats.rate(top1),
                top1_95ci=stats.bootstrap_ci(top1),
                top3=stats.rate(_bools(g["top3"])),
                layer=stats.rate(_bools(g["layer_ok"])),
                evidence_validity=round(float(g["evidence_validity"].fill_null(0).mean()), 4),
                parsed=stats.rate(_bools(g["parsed_ok"])),
                mean_confidence=(
                    round(float(c), 3)
                    if (c := g["confidence"].drop_nulls().mean()) is not None
                    else None
                ),
                healthy_false_alarms=(
                    f"{int((healthy['parsed_ok'].fill_null(False) & ~healthy['top1'].fill_null(False)).sum())}"
                    f" of {healthy.height}"
                    if healthy.height
                    else None
                ),
            )
            rows.append(row)
        out = {
            "rows": rows,
            "perturbation": perturbation,
            "link_rule": link_rule,
            "link_rule_note": (
                "Exploratory, not pre-registered: on a link fault, naming either end of the "
                "link with the right category counts as correct. Hypothesis tests use the "
                "official rule."
                if link_rule == "either_end"
                else None
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }
        if format == "markdown":
            cols = [
                ("runs", "Runs"),
                ("top1", "Top-1"),
                ("top1_95ci", "Top-1 95% CI"),
                ("top3", "Top-3"),
                ("layer", "Layer"),
                ("evidence_validity", "Evidence validity"),
                ("parsed", "Parsed"),
                ("mean_confidence", "Mean confidence"),
                ("healthy_false_alarms", "Healthy false alarms"),
            ]
            out["markdown"] = _md_table(
                [k.capitalize() for k in keys] + [h for _, h in cols],
                [[r[k] for k in keys] + [r[c] for c, _ in cols] for r in rows],
            )
        elif format == "csv":
            out["csv"] = _csv_text(rows)
        return out

    def compare_models(
        self,
        model_a: str,
        model_b: str,
        condition: str = "combined",
        metric: str = "top1",
        perturbation: str = "p0",
        format: str = "json",
    ) -> dict[str, Any]:
        _check_format(format)
        if metric not in ("top1", "top3", "layer_ok", "parsed_ok"):
            raise ToolError("metric must be top1, top3, layer_ok or parsed_ok")
        df = self._filter(self._runs(), [model_a, model_b], [condition], perturbation)
        a = df.filter(pl.col("model_id") == model_a).select(
            "incident_id", pl.col(metric).fill_null(False).alias("a")
        )
        b = df.filter(pl.col("model_id") == model_b).select(
            "incident_id", pl.col(metric).fill_null(False).alias("b")
        )
        j = a.join(b, on="incident_id")
        if not j.height:
            raise ToolError("The two models share no scored snapshots under that condition.")
        both = int((j["a"] & j["b"]).sum())
        only_a = int((j["a"] & ~j["b"]).sum())
        only_b = int((~j["a"] & j["b"]).sum())
        neither = j.height - both - only_a - only_b
        diff = round((only_a - only_b) / j.height, 4)
        p = stats.mcnemar_exact(only_a, only_b)
        out = {
            "paired_snapshots": j.height,
            "metric": metric,
            model_a: stats.rate(_bools(j["a"])),
            model_b: stats.rate(_bools(j["b"])),
            "difference_a_minus_b": diff,
            "both_right": both,
            "only_a_right": only_a,
            "only_b_right": only_b,
            "both_wrong": neither,
            "mcnemar_exact_p": p,
            "only_a_examples": j.filter(pl.col("a") & ~pl.col("b"))["incident_id"].to_list()[:5],
            "only_b_examples": j.filter(~pl.col("a") & pl.col("b"))["incident_id"].to_list()[:5],
            "reading": (
                "No statistically significant difference at this sample size."
                if p >= 0.05
                else f"{model_a if diff > 0 else model_b} is reliably better here (p < 0.05)."
            ),
        }
        if format == "markdown":
            out["markdown"] = (
                _md_table(
                    ["", model_b + " right", model_b + " wrong"],
                    [
                        [model_a + " right", str(both), str(only_a)],
                        [model_a + " wrong", str(only_b), str(neither)],
                    ],
                )
                + f"\n\n{metric} on {j.height} paired snapshots ({condition}, {perturbation}): "
                f"{model_a} {_md_cell(out[model_a])}, {model_b} {_md_cell(out[model_b])}; "
                f"McNemar exact p = {p:.3g}."
            )
        return out

    def condition_effect(
        self,
        model: str,
        metric: str = "top1",
        perturbation: str = "p0",
        source: str = "all",
    ) -> dict[str, Any]:
        """Combined evidence vs each single signal on the same snapshots (the paper's RQ1)."""
        if metric not in ("top1", "top3", "layer_ok", "parsed_ok"):
            raise ToolError("metric must be top1, top3, layer_ok or parsed_ok")
        df = self._filter(self._runs(source), [model], None, perturbation)
        by_cond = {
            c: df.filter(pl.col("condition") == c).select(
                "incident_id", pl.col(metric).fill_null(False).alias(c)
            )
            for c in CONDITIONS
        }
        if not by_cond["combined"].height:
            raise ToolError(f"{model} has no scored runs under the combined condition yet.")
        coverage = {c: by_cond[c].height for c in CONDITIONS}
        # Compare every signal on the same snapshots, or a signal scored on an easier
        # subset (partial runs) could look best.
        common = set(by_cond["combined"]["incident_id"].to_list())
        for c in CONDITIONS:
            common &= set(by_cond[c]["incident_id"].to_list())
        if not common:
            raise ToolError(
                f"No snapshot of {model} is scored under all four conditions yet "
                f"(snapshots per condition: {coverage})."
            )
        keep = pl.col("incident_id").is_in(sorted(common))
        combined = by_cond["combined"].filter(keep)
        singles = []
        for c in (c for c in CONDITIONS if c != "combined"):
            j = combined.join(by_cond[c].filter(keep), on="incident_id")
            only_comb = int((j["combined"] & ~j[c]).sum())
            only_single = int((~j["combined"] & j[c]).sum())
            p = stats.mcnemar_exact(only_comb, only_single)
            singles.append(
                {
                    "condition": c,
                    "paired_snapshots": j.height,
                    "single_rate": stats.rate(_bools(j[c])),
                    "combined_rate": stats.rate(_bools(j["combined"])),
                    "difference_combined_minus_single": round(
                        (only_comb - only_single) / j.height, 4
                    ),
                    "only_combined_right": only_comb,
                    "only_single_right": only_single,
                    "mcnemar_exact_p": p,
                }
            )
        best = max(singles, key=lambda r: (r["single_rate"] or 0, -r["paired_snapshots"]))
        diff = best["difference_combined_minus_single"]
        if best["mcnemar_exact_p"] >= 0.05:
            reading = (
                f"No statistically significant difference between combined evidence and {best['condition']}, "
                "the best single signal, at this sample size."
            )
        elif diff > 0:
            reading = f"Combined evidence reliably beats {best['condition']} (p < 0.05)."
        else:
            reading = f"{best['condition']} alone reliably beats combined evidence (p < 0.05)."
        return {
            "model": model,
            "metric": metric,
            "perturbation": perturbation,
            "common_snapshots": len(common),
            "snapshots_per_condition": coverage,
            "best_single": best["condition"],
            "combined_vs_best": best,
            "combined_vs_each": singles,
            "reading": reading,
            "caveat": (
                "The best single signal is picked after looking at these results, so its "
                "p-value is optimistic; treat it as exploratory unless the paper fixed the "
                "comparison in advance."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def layer_gap(
        self,
        model: str,
        condition: str = "combined",
        perturbation: str = "p0",
        source: str = "all",
    ) -> dict[str, Any]:
        """Layer accuracy on network vs application faults, with Fisher's exact test (RQ2)."""
        conditions = None if condition == "all" else [condition]
        df = self._filter(self._runs(source), [model], conditions, perturbation)
        if not df.height:
            raise ToolError(f"{model} has no scored runs under {condition} yet.")
        groups = {}
        parts = {
            "application": ["application"],
            "network": ["network"],
            "hardware": ["hardware"],
            "network_and_hardware": ["network", "hardware"],
        }
        for name, members in parts.items():
            sub = df.filter(pl.col("fault_group").is_in(members))
            ok = _bools(sub["layer_ok"])
            groups[name] = {
                "runs": sub.height,
                "layer_right": sum(ok),
                "layer_accuracy": stats.rate(ok),
                "layer_95ci": stats.bootstrap_ci(ok),
                "top1": stats.rate(_bools(sub["top1"])),
            }
        # The paper's RQ2 counts the hardware-arm cases on the network side.
        app, net = groups["application"], groups["network_and_hardware"]
        if not app["runs"] or not net["runs"]:
            raise ToolError("Need runs on both application and network faults to compare.")
        p = stats.fisher_exact(
            net["layer_right"],
            net["runs"] - net["layer_right"],
            app["layer_right"],
            app["runs"] - app["layer_right"],
        )
        gap = round(net["layer_accuracy"] - app["layer_accuracy"], 4)
        pooled = condition == "all"
        if pooled:
            reading = (
                "Pooled conditions repeat each snapshot, so no significance reading is given; "
                "run it per condition for a test."
            )
        elif p >= 0.05:
            reading = (
                "No statistically significant evidence of a layer-accuracy gap between "
                "network and application faults; with small groups that is not proof they match."
            )
        else:
            way = "less" if gap < 0 else "more"
            reading = (
                f"The model places network faults in the right layer {way} often "
                "(unadjusted p < 0.05)."
            )
        caveat = (
            "Network includes the hardware-arm cases, as in the paper's RQ2. Snapshots differ "
            "between the groups, so this is an unpaired test, and p is not Holm-adjusted "
            "across RQ1 and RQ2 as the paper does."
        )
        if pooled:
            caveat += (
                " With condition='all' the same snapshot counts once per condition, so the "
                "p-value and the 95% intervals are too small."
            )
        return {
            "model": model,
            "condition": condition,
            "perturbation": perturbation,
            "groups": groups,
            "gap_network_minus_application": gap,
            "fisher_exact_p": p,
            "reading": reading,
            "caveat": caveat,
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def hardest_snapshots(
        self,
        metric: str = "top1",
        perturbation: str = "p0",
        source: str = "all",
        limit: int = 10,
    ) -> dict[str, Any]:
        """Snapshots ranked by how many model x condition runs got them right."""
        if metric not in ("top1", "top3", "layer_ok"):
            raise ToolError("metric must be top1, top3 or layer_ok")
        df = self._filter(self._runs(source), perturbation=perturbation)
        if not df.height:
            raise ToolError(f"No scored runs under {perturbation} yet.")
        per = (
            df.group_by("incident_id", "fault", "fault_group")
            .agg(
                pl.len().alias("runs"),
                pl.col(metric).fill_null(False).cast(pl.Int64).sum().alias("right"),
            )
            .with_columns((pl.col("right") / pl.col("runs")).round(4).alias("rate"))
            .sort(["rate", "runs", "incident_id"], descending=[False, True, False])
        )
        rows = per.rename({"incident_id": "snapshot"}).to_dicts()
        runs = per["runs"]
        return {
            "metric": metric,
            "perturbation": perturbation,
            "snapshots": per.height,
            "never_right": int((per["right"] == 0).sum()),
            "always_right": int((per["right"] == per["runs"]).sum()),
            "hardest": rows[:limit],
            "easiest": rows[::-1][:limit],
            "caveat": (
                None
                if runs.min() == runs.max()
                else "Snapshots have different run counts (some results are partial), so "
                "compare rates, not counts."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def snapshot_brief(
        self, incident: str, perturbation: str = "p0", source: str = "all"
    ) -> dict[str, Any]:
        """One snapshot: its fault and group, and which model x condition runs got it right."""
        df = self._filter(self._runs(source), perturbation=perturbation)
        known = self._known_incidents(df)
        if incident not in known:
            raise ToolError(f"No scored runs for {incident!r}; snapshots seen: {known[:10]}")
        sub = df.filter(pl.col("incident_id") == incident).sort("model_id", "condition")
        runs = [
            {
                "model": r["model_id"],
                "condition": r["condition"],
                "top1": bool(r["top1"]),
                "top3": bool(r["top3"]),
                "layer_ok": bool(r["layer_ok"]),
                "parsed": bool(r["parsed_ok"]),
                "blamed": outputs.summarise(r["raw_output"], max_hypotheses=1),
            }
            for r in sub.to_dicts()
        ]
        right = [f"{r['model']} / {r['condition']}" for r in runs if r["top1"]]
        return {
            "snapshot": incident,
            "fault": sub["fault"][0],
            "fault_group": sub["fault_group"][0],
            "perturbation": perturbation,
            "runs": len(runs),
            "top1_right": len(right),
            "right_by": right,
            "results": runs,
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def calibration(
        self,
        model: str,
        condition: str = "combined",
        perturbation: str = "p0",
        source: str = "all",
        bins: int = 5,
    ) -> dict[str, Any]:
        """Stated confidence vs top-1 accuracy in equal-width bins, with expected calibration error."""
        if not 2 <= bins <= 10:
            raise ToolError("bins must be between 2 and 10")
        conditions = None if condition == "all" else [condition]
        df = self._filter(self._runs(source), [model], conditions, perturbation)
        df = df.filter(
            (pl.col("fault_group") != "healthy")
            & pl.col("parsed_ok").fill_null(False)
            & pl.col("confidence").is_not_null()
        )
        if not df.height:
            raise ToolError(f"{model} has no parsed answers with a confidence under {condition}.")
        conf = [min(max(float(c), 0.0), 1.0) for c in df["confidence"].to_list()]
        right = _bools(df["top1"])
        n = len(conf)
        rows, ece = [], 0.0
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            idx = [i for i, c in enumerate(conf) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
            if not idx:
                rows.append({"bin": f"{lo:.4g}-{hi:.4g}", "answers": 0})
                continue
            acc = sum(right[i] for i in idx) / len(idx)
            mc = sum(conf[i] for i in idx) / len(idx)
            ece += len(idx) / n * abs(acc - mc)
            rows.append(
                {
                    "bin": f"{lo:.4g}-{hi:.4g}",
                    "answers": len(idx),
                    "mean_confidence": round(mc, 4),
                    "top1_accuracy": round(acc, 4),
                    "gap": round(mc - acc, 4),
                }
            )
        mean_conf = sum(conf) / n
        acc = sum(right) / n
        over = round(mean_conf - acc, 4)
        return {
            "model": model,
            "condition": condition,
            "perturbation": perturbation,
            "answers": n,
            "mean_confidence": round(mean_conf, 4),
            "top1_accuracy": round(acc, 4),
            "overconfidence": over,
            "expected_calibration_error": round(ece, 4),
            "bins": rows,
            "reading": (
                "Overconfident: it states more confidence than its accuracy."
                if over > 0.05
                else "Underconfident: it is right more often than it says."
                if over < -0.05
                else "Confidence roughly matches accuracy overall."
            ),
            "caveat": (
                "Uses parsed answers on fault snapshots only (healthy ones left out), with the "
                "top hypothesis's confidence; bins with few answers are noisy."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def blame_map(
        self,
        model: str,
        condition: str = "combined",
        perturbation: str = "p0",
        source: str = "all",
        top: int = 3,
    ) -> dict[str, Any]:
        """For each fault, what the model's top hypothesis blamed most often."""
        conditions = None if condition == "all" else [condition]
        df = self._filter(self._runs(source), [model], conditions, perturbation)
        if not df.height:
            raise ToolError(f"{model} has no scored runs under {condition} yet.")
        blames: dict[str, Counter] = {}
        groups: dict[str, str] = {}
        for r in df.select("fault", "fault_group", "raw_output").to_dicts():
            a = outputs.summarise(r["raw_output"], max_hypotheses=1)
            if not a["readable"]:
                label = "unreadable answer"
            elif a.get("abstain") or not a["hypotheses"]:
                label = "abstained"
            else:
                h = a["hypotheses"][0]
                svc = outputs.norm_service(str(h.get("service") or "?"))
                cat = outputs.norm_category(str(h.get("category") or "?"))
                label = f"{svc} / {cat}"
            blames.setdefault(r["fault"], Counter())[label] += 1
            groups[r["fault"]] = r["fault_group"]
        faults = []
        for fault in sorted(blames, key=lambda f: (groups[f], f)):
            c = blames[fault]
            n = sum(c.values())
            faults.append(
                {
                    "fault": fault,
                    "fault_group": groups[fault],
                    "runs": n,
                    "most_blamed": [
                        {"blamed": k, "times": v, "share": round(v / n, 4)}
                        for k, v in c.most_common(top)
                    ],
                }
            )
        return {
            "model": model,
            "condition": condition,
            "perturbation": perturbation,
            "faults": faults,
            "caveat": "Counts the top hypothesis only, as service / category after the harness's normalisation.",
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def cost_speed(
        self, models: list[str] | None = None, perturbation: str = "p0", source: str = "all"
    ) -> dict[str, Any]:
        """Tokens and latency per model and condition, and how far a free tier's daily caps go."""
        df = self._filter(self._runs(source), models, None, perturbation)
        if not df.height:
            raise ToolError(f"No scored runs under {perturbation} yet.")
        rows = (
            df.group_by("model_id", "condition")
            .agg(
                pl.len().alias("runs"),
                pl.col("prompt_tokens").mean().round(0).alias("mean_prompt_tokens"),
                pl.col("completion_tokens").mean().round(0).alias("mean_answer_tokens"),
                pl.col("latency_ms").median().round(0).alias("median_latency_ms"),
                pl.col("latency_ms").quantile(0.9, "nearest").alias("p90_latency_ms"),
            )
            .sort("model_id", "condition")
            .rename({"model_id": "model"})
            .to_dicts()
        )
        quota = []
        for m, g in df.group_by("model_id"):
            model = m[0]
            provider = g["provider"][0] if "provider" in g.columns else None
            lim = LIMITS.get(provider or "")
            known = g.filter(
                pl.col("prompt_tokens").is_not_null() & pl.col("completion_tokens").is_not_null()
            )
            per_run = (
                (known["prompt_tokens"] + known["completion_tokens"]).mean()
                if known.height
                else None
            )
            caps = {}
            if lim and lim.tpd and per_run:
                caps["by_daily_tokens"] = int(lim.tpd // per_run)
            if lim and lim.rpd:
                caps["by_daily_requests"] = lim.rpd
            quota.append(
                {
                    "model": model,
                    "provider": provider,
                    "mean_tokens_per_run": round(per_run) if per_run else None,
                    "runs_with_token_counts": f"{known.height} of {g.height}",
                    "runs_per_day_on_free_tier": (
                        min(caps.values()) if caps and (per_run or not lim.tpd) else None
                    ),
                    "limited_by": (
                        "token counts missing"
                        if lim and lim.tpd and not per_run
                        else min(caps, key=caps.get)
                        if caps
                        else "no daily cap"
                    ),
                }
            )
        return {
            "perturbation": perturbation,
            "by_model_and_condition": rows,
            "free_tier": sorted(quota, key=lambda q: q["model"]),
            "caveat": (
                "Daily caps are the harness's free-tier settings, a little under the published "
                "ones; per-minute caps also slow runs down but are not counted here."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def actions(
        self,
        model: str,
        condition: str = "combined",
        perturbation: str = "p0",
        source: str = "all",
    ) -> dict[str, Any]:
        """Remediation actions chosen, and how often each fits the true fault's layer."""
        conditions = None if condition == "all" else [condition]
        df = self._filter(self._runs(source), [model], conditions, perturbation)
        df = df.filter(pl.col("parsed_ok").fill_null(False) & pl.col("action_type").is_not_null())
        if not df.height:
            raise ToolError(f"{model} has no parsed answers with an action under {condition}.")
        rows = df.select("action_type", "action_target", "fault_group").to_dicts()
        fits = [
            ACTION_LAYER.get(r["action_type"]) == GROUP_LAYER.get(r["fault_group"]) for r in rows
        ]
        by_action = Counter(r["action_type"] for r in rows)
        by_group: dict[str, list[bool]] = {}
        for r, ok in zip(rows, fits, strict=True):
            by_group.setdefault(r["fault_group"], []).append(ok)
        unknown = sorted({r["action_type"] for r in rows} - set(ACTION_LAYER))
        return {
            "model": model,
            "condition": condition,
            "perturbation": perturbation,
            "answers": len(rows),
            "actions_chosen": [
                {
                    "action": a,
                    "acts_on": ACTION_LAYER.get(a, "unknown"),
                    "times": n,
                    "share": round(n / len(rows), 4),
                }
                for a, n in by_action.most_common()
            ],
            "fits_true_layer": stats.rate(fits),
            "fits_true_layer_95ci": stats.bootstrap_ci(fits),
            "fits_by_fault_group": {
                g: {"answers": len(v), "fits": stats.rate(v)} for g, v in sorted(by_group.items())
            },
            "unknown_actions": unknown or None,
            "caveat": (
                "An action fits when it acts on the true fault's layer: restart and "
                "disable_feature on application faults, clear_network_fault on network and "
                "hardware faults, no_action on healthy snapshots. It does not check the target."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def perturbation_effect(
        self,
        model: str,
        metric: str = "top1",
        condition: str = "combined",
        source: str = "all",
    ) -> dict[str, Any]:
        """p0 (real service names) vs p1 (anonymised names), paired on the same snapshots (RQ3)."""
        if metric not in ("top1", "top3", "layer_ok", "parsed_ok"):
            raise ToolError("metric must be top1, top3, layer_ok or parsed_ok")
        conditions = None if condition == "all" else [condition]
        df = self._filter(self._runs(source), [model], conditions, perturbation=None)
        keys = ["incident_id", "condition"]

        def side(p: str) -> pl.DataFrame:
            return (
                df.filter(pl.col("perturbation") == p)
                .select(*keys, pl.col(metric).fill_null(False).alias(p))
                .unique(subset=keys, keep="first")
            )

        p0, p1 = side("p0"), side("p1")
        if not p1.height:
            raise ToolError(f"{model} has no p1 (anonymised names) runs under {condition} yet.")
        j = p0.join(p1, on=keys, how="inner")
        if not j.height:
            raise ToolError("No snapshot was run under both p0 and p1 for this model yet.")
        only_p0 = int((j["p0"] & ~j["p1"]).sum())
        only_p1 = int((~j["p0"] & j["p1"]).sum())
        r0, r1 = stats.rate(_bools(j["p0"])), stats.rate(_bools(j["p1"]))
        drop = round((r0 or 0) - (r1 or 0), 4)
        # Pooled conditions give each snapshot several pairs, which McNemar would treat
        # as independent, so only describe them.
        p = None if condition == "all" else stats.mcnemar_exact(only_p0, only_p1)
        if p is None:
            reading = (
                "Descriptive only: pooled conditions count each snapshot more than once. "
                "Pick one condition for a significance test."
            )
        elif p >= 0.05:
            reading = (
                "No statistically significant change when service names are anonymised "
                "at this sample size."
            )
        elif drop > 0:
            reading = "Scores drop when names are anonymised (p < 0.05): names carry the model."
        else:
            reading = "Scores rise when names are anonymised (p < 0.05)."
        return {
            "model": model,
            "metric": metric,
            "condition": condition,
            "paired_runs": j.height,
            "p0_rate": r0,
            "p1_rate": r1,
            "drop_p0_minus_p1": drop,
            "only_p0_right": only_p0,
            "only_p1_right": only_p1,
            "mcnemar_exact_p": p,
            "reading": reading,
            "caveat": (
                "Paired on snapshot and condition runs present under both p0 and p1. Groundwork "
                "for RQ3; not Holm-adjusted with RQ1 and RQ2."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def fault_catalog(self) -> dict[str, Any]:
        """Every fault the benchmark injects, its group, and the link it breaks if any."""
        faults = []
        for f in (*FAULTS, *HW_FAULTS):
            edge = EDGES.get(f)
            faults.append(
                {
                    "fault": f,
                    "group": group_of(f),
                    "link": f"{edge[0][0]} -> {edge[0][1]}" if edge else None,
                    "category_on_link": edge[1] if edge else None,
                }
            )
        return {
            "faults": faults,
            "conditions": list(CONDITIONS),
            "perturbations": {"p0": "real service names", "p1": "anonymised service names"},
            "note": "On a link fault the official label is the downstream end of the link.",
        }

    def latest_results(self) -> str:
        """The current scores table as Markdown, for the results resource."""
        r = self.score_summary(format="markdown")
        if not r.get("rows"):
            return "No scored runs yet."
        head = "# Rootline results (p0, official scoring)\n\n"
        tail = f"\n\n{r['note']}" if r.get("note") else ""
        return head + r["markdown"] + tail

    def status(self) -> dict[str, Any]:
        """Version, newest data and queue progress, for the /status page."""
        queues = list(self.store.queues())
        newest = max((q.last_update for q in queues if q.last_update), default=None)
        progress = []
        for q in queues:
            for mid, c in sorted(q.counts.items()):
                total = sum(c.values())
                progress.append(
                    {
                        "model": mid,
                        "done": c.get("done", 0),
                        "failed": c.get("failed", 0),
                        "total": total,
                        "percent_done": round(100 * c.get("done", 0) / total, 1) if total else 0,
                    }
                )
        df = self._runs()
        runs = df.group_by("model_id").len().sort("model_id").rows() if df.height else []
        return {
            "version": __version__,
            "mode": "mock (made-up data)" if self.settings.mock else "live",
            "checked_at": _local_time(datetime.now(UTC).timestamp()),
            "last_data_update": _local_time(newest),
            "queues": progress,
            "scored_runs": [{"model": m, "runs": n} for m, n in runs],
            "warm_up": self.warm,
        }

    def warm_up(self) -> dict[str, Any]:
        """Fill the caches once at start, so the first call after a cold start is quick."""
        start = time.monotonic()
        result: dict[str, Any] = {"state": "running"}
        self.warm = result
        try:
            rows = self._runs().height
            queues = len(self.store.queues())
            result.update(state="done", runs=rows, queues=queues)
        except Exception as e:  # warm-up must never take the server down
            result.update(state="failed", error=f"{type(e).__name__}: {e}"[:200])
        result["seconds"] = round(time.monotonic() - start, 2)
        result["finished_at"] = _local_time(datetime.now(UTC).timestamp())
        return result

    def fault_breakdown(
        self,
        model: str,
        metric: str = "top1",
        perturbation: str = "p0",
        source: str = "all",
    ) -> dict[str, Any]:
        """Hit rate per fault and condition, worst fault first, with the faults never got."""
        if metric not in ("top1", "top3", "layer_ok"):
            raise ToolError("metric must be top1, top3 or layer_ok")
        df = self._filter(self._runs(source), [model], None, perturbation)
        if not df.height:
            raise ToolError(f"{model} has no scored runs under {perturbation} yet.")
        healthy = df.filter(pl.col("fault") == "healthy")
        false_alarms = int(
            (healthy["parsed_ok"].fill_null(False) & ~healthy["top1"].fill_null(False)).sum()
        )
        faults = []
        for (fault,), g in df.filter(pl.col("fault") != "healthy").group_by("fault"):
            hits = _bools(g[metric])
            by_cond = {
                c: f"{sum(h)} of {len(h)}"
                for c in CONDITIONS
                if (h := _bools(g.filter(pl.col("condition") == c)[metric]))
            }
            faults.append(
                {
                    "fault": fault,
                    "group": group_of(fault),
                    "runs": len(hits),
                    "right": sum(hits),
                    "rate": stats.rate(hits),
                    "by_condition": by_cond,
                }
            )
        faults.sort(key=lambda f: (f["rate"] or 0, -f["runs"], f["fault"]))
        never = [f["fault"] for f in faults if f["right"] == 0]
        return {
            "model": model,
            "metric": metric,
            "perturbation": perturbation,
            "faults": faults,
            "never_right": never,
            "always_right": [f["fault"] for f in faults if f["right"] == f["runs"]],
            "healthy_false_alarms": (
                f"{false_alarms} of {healthy.height}" if healthy.height else None
            ),
            "caveat": (
                "Healthy snapshots have no fault, so they are left out of the list and shown "
                "as false alarms instead. Each fault has only a few snapshots, so one rate rests on a handful of runs; "
                "read it as where to look, not as a result."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def evidence_check(
        self, model: str, perturbation: str = "p0", source: str = "all"
    ) -> dict[str, Any]:
        """How often the evidence a model cites belongs to the true root-cause service."""
        df = self._filter(self._runs(source), [model], None, perturbation)
        df = df.filter((pl.col("fault") != "healthy") & pl.col("parsed_ok").fill_null(False))
        if not df.height:
            raise ToolError(
                f"{model} has no parsed answers on fault snapshots under {perturbation}."
            )

        def summary(g: pl.DataFrame) -> dict[str, Any]:
            cited = g.filter(pl.col("evidence_validity").is_not_null())
            v = cited["evidence_validity"]

            def mean(x: pl.Series) -> float | None:
                return round(float(x.mean()), 4) if x.len() else None

            right = cited.filter(pl.col("top1").fill_null(False))["evidence_validity"]
            wrong = cited.filter(~pl.col("top1").fill_null(False))["evidence_validity"]
            return {
                "answers": g.height,
                "cited_any": cited.height,
                "mean_validity": mean(v),
                "all_on_target": f"{int((v == 1).sum())} of {cited.height}",
                "none_on_target": f"{int((v == 0).sum())} of {cited.height}",
                "mean_when_top1_right": mean(right),
                "mean_when_top1_wrong": mean(wrong),
            }

        by_cond = [
            {"condition": c, **summary(g)}
            for c in CONDITIONS
            if (g := df.filter(pl.col("condition") == c)).height
        ]
        return {
            "model": model,
            "perturbation": perturbation,
            "overall": summary(df),
            "by_condition": by_cond,
            "how_scored": (
                "Validity is the share of evidence IDs cited for the top answer that belong to "
                "the true root-cause service. Answers that cite nothing are not scored, and "
                "healthy snapshots and unparsed answers are left out."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def progress_history(self, model: str | None = None, days: int = 14) -> dict[str, Any]:
        """Jobs finished per day (local time) from the queues, and whether the pace keeps up."""
        if not 1 <= days <= 90:
            raise ToolError("days must be between 1 and 90")
        per_day: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        left: dict[str, int] = defaultdict(int)
        for q in self.store.queues():
            for mid, t in q.done_times:
                if model and mid != model:
                    continue
                day = datetime.fromtimestamp(t, UTC).astimezone(_tz()).date().isoformat()
                per_day[mid][day] += 1
            for mid, c in q.counts.items():
                if not model or mid == model:
                    left[mid] += c.get("pending", 0) + c.get("running", 0)
        if model and model not in per_day and model not in left:
            raise ToolError(f"no queue has jobs for {model}")
        today = datetime.now(UTC).astimezone(_tz()).date()
        last3 = [(today - timedelta(days=i)).isoformat() for i in range(3)]
        window = [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
        models = []
        for mid in sorted(set(per_day) | set(left)):
            counts = [per_day[mid].get(d, 0) for d in window]
            done = sum(counts)
            pace = round(done / days, 2)
            remaining = left[mid]
            models.append(
                {
                    "model": mid,
                    "done_by_day": [
                        {"day": d, "done": n} for d, n in zip(window, counts, strict=True) if n
                    ],
                    "done_in_window": done,
                    "active_days": sum(1 for n in counts if n),
                    "pace_per_day": pace,
                    "left": remaining,
                    "days_left_at_pace": (
                        0 if not remaining else (round(remaining / pace, 1) if pace else None)
                    ),
                    "stalled": bool(remaining) and not any(per_day[mid].get(d) for d in last3),
                }
            )
        return {
            "window": f"{window[0]} to {window[-1]}",
            "models": models,
            "how_read": (
                "Counts jobs by the day the queue last marked them done. A retried job counts "
                "on its last day only. stalled means work is left but nothing finished in the "
                "last 3 days."
            ),
            "note": "Mock data: made-up numbers." if self.settings.mock else None,
        }

    def show_cases(
        self,
        model: str,
        condition: str = "combined",
        kind: str = "wrong",
        fault: str | None = None,
        limit: int = 5,
        include_raw: bool = False,
        perturbation: str = "p0",
    ) -> dict[str, Any]:
        if kind not in CASE_KINDS:
            raise ToolError(f"kind must be one of {list(CASE_KINDS)}")
        df = self._filter(self._runs(), [model], [condition], perturbation)
        parsed = pl.col("parsed_ok").fill_null(False)
        top1 = pl.col("top1").fill_null(False)
        healthy = pl.col("fault") == "healthy"
        pick = {
            "wrong": parsed & ~top1 & ~healthy,
            "right": top1 & ~healthy,
            "unparsed": ~parsed,
            "overconfident": parsed & ~top1 & ~healthy & (pl.col("confidence").fill_null(0) >= 0.8),
            "false_alarm": parsed & ~top1 & healthy,
        }[kind]
        sub = df.filter(pick)
        if fault:
            sub = sub.filter(pl.col("fault") == fault)
        sub = sub.sort("incident_id")
        cases = []
        for r in sub.head(max(1, min(limit, 20))).to_dicts():
            case = {
                "incident": r["incident_id"],
                "fault": r["fault"],
                "fault_group": r["fault_group"],
                "top1": r["top1"],
                "top3": r["top3"],
                "layer_ok": r["layer_ok"],
                "evidence_validity": r["evidence_validity"],
                "answer": outputs.summarise(r["raw_output"]),
            }
            if include_raw:
                case["raw_output"] = (r["raw_output"] or "")[:4000]
            cases.append(case)
        return {
            "matching": sub.height,
            "shown": len(cases),
            "kind": kind,
            "cases": cases,
            "note": "The fault name is the incident's ground truth; the model never saw it.",
        }
