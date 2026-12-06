from __future__ import annotations

import polars as pl
import pytest

from rootline_mcp.config import Settings
from rootline_mcp.runner import NoBackend
from rootline_mcp.tools import ToolError, Tools


def test_overview_sees_both_sources(tools):
    o = tools.overview()
    assert {f["source"] for f in o["result_files"]} == {"published", "work"}
    assert o["snapshots_seen"] == 42
    assert o["queues"][0]["total"] == 168


def test_runs_are_unique_and_exports_win(store):
    df = store.runs()
    assert df["run_id"].n_unique() == df.height == 168 * 2 + 150


def test_list_models_plans_the_remaining_groq_jobs(tools):
    rows = {m["model"]: m for m in tools.list_models()["models"]}
    groq = rows["gpt-oss-120b@groq"]
    assert groq["runs_in_results"] == 150 and groq["full_sweep_jobs"] == 168
    assert groq["days_for_remaining"] == 0.7  # 18 jobs at 25 a day
    assert rows["qwen3-8b-q4@ollama"]["runs_on"].startswith("your computer")


def test_start_run_plans_before_starting(tools):
    plan = tools.start_run("gpt-oss-120b@groq")
    assert plan["started"] is False and plan["plan"]["jobs_to_run"] == 18
    started = tools.start_run("gpt-oss-120b@groq", confirm=True)
    assert started["started"] is True and started["run"]["status"] == "queued"
    assert tools.run_status()["recent_runs"][0]["title"] == "score gpt-oss-120b@groq"


def test_start_run_refuses_without_protection(store):
    t = Tools(Settings(), store, NoBackend(), runs_allowed=False)
    with pytest.raises(ToolError, match="ROOTLINE_MCP_TOKEN"):
        t.start_run("gpt-oss-120b@groq", confirm=True)
    with pytest.raises(ToolError, match="unknown model"):
        t.start_run("gpt-5@nowhere")
    with pytest.raises(ToolError, match="incident ids"):
        t.start_run("gpt-oss-120b@groq", incidents=["../etc"])


def test_status_and_failures(tools):
    q = tools.run_status("gpt-oss-120b@groq")["queues"][0]
    assert (q["done"], q["pending"], q["failed"]) == (150, 12, 6)
    f = tools.list_failures()
    assert f["failed_jobs"] == 6 and f["by_error"][0]["error"] == "RateLimitError"


def test_merge_checks_and_writes_locally(tools, mock_root):
    r = tools.merge_results()
    assert r["queue_vs_export"] == [
        {"provider": "groq", "done_in_queue": 150, "rows_in_export": 150, "match": True}
    ]
    groq = next(c for c in r["completeness"] if c["model"] == "gpt-oss-120b@groq")
    assert groq["missing"] == 18
    assert r["problems"] == ["none"]
    w = tools.merge_results(write=True)
    out = pl.read_parquet(mock_root / "work" / "runs.parquet")
    assert w["written_to"].endswith("runs.parquet") and out.height == 486


def test_merge_flags_a_queue_export_mismatch(tools, mock_root):
    df = pl.read_parquet(mock_root / "work" / "runs-groq.parquet")
    df.head(140).write_parquet(mock_root / "work" / "runs-groq.parquet")
    r = tools.merge_results()
    assert any("run export again" in p for p in r["problems"])


def test_merge_refuses_conflicts(tools, mock_root):
    df = pl.read_parquet(mock_root / "work" / "runs-groq.parquet")
    df.head(3).with_columns(~pl.col("top1")).write_parquet(
        mock_root / "work" / "runs-cerebras.parquet"
    )
    r = tools.merge_results()
    assert len(r["conflicting_run_ids"]) == 3
    with pytest.raises(ToolError, match="differ"):
        tools.merge_results(write=True)


def test_score_summary_groups_and_intervals(tools):
    rows = tools.score_summary(group_by=["model", "group"], conditions=["combined"])["rows"]
    groups = {r["group"] for r in rows}
    assert groups == {"application", "network", "hardware", "healthy"}
    r = next(r for r in rows if r["model"] == "gemma3-4b-q4@ollama" and r["group"] == "healthy")
    assert r["runs"] == 2 and r["healthy_false_alarms"] == "2 of 2"
    for r in rows:
        lo, hi = r["top1_95ci"]
        assert lo <= r["top1"] <= hi
    with pytest.raises(ToolError, match="can't group"):
        tools.score_summary(group_by=["colour"])
    with pytest.raises(ToolError, match="no results"):
        tools.score_summary(models=["nobody@nowhere"])


def test_compare_models_is_paired(tools):
    c = tools.compare_models("gemma3-4b-q4@ollama", "qwen3-8b-q4@ollama")
    assert c["paired_snapshots"] == 42
    assert c["both_right"] + c["only_a_right"] + c["only_b_right"] + c["both_wrong"] == 42
    assert 0 <= c["mcnemar_exact_p"] <= 1


def test_show_cases(tools):
    wrong = tools.show_cases("gpt-oss-120b@groq", kind="wrong", limit=3)
    assert wrong["shown"] == 3
    case = wrong["cases"][0]
    assert case["answer"]["readable"] and case["fault"] != "healthy" and not case["top1"]
    fa = tools.show_cases("gemma3-4b-q4@ollama", kind="false_alarm")
    assert fa["matching"] == 2 and all(c["fault"] == "healthy" for c in fa["cases"])
    un = tools.show_cases(
        "qwen3-8b-q4@ollama", condition="metrics", kind="unparsed", include_raw=True
    )
    assert all(not c["answer"]["readable"] and "raw_output" in c for c in un["cases"])


def test_condition_effect_pairs_combined_with_each_single(tools):
    r = tools.condition_effect("qwen3-8b-q4@ollama")
    singles = {s["condition"]: s for s in r["combined_vs_each"]}
    assert set(singles) == {"metrics", "traces", "logs"}
    assert all(s["paired_snapshots"] == 42 for s in singles.values())
    assert r["common_snapshots"] == 42
    best = r["combined_vs_best"]
    assert r["best_single"] == best["condition"]
    assert best["single_rate"] == max(s["single_rate"] for s in singles.values())
    for s in singles.values():
        diff = (s["only_combined_right"] - s["only_single_right"]) / 42
        assert s["difference_combined_minus_single"] == round(diff, 4)
        assert 0 <= s["mcnemar_exact_p"] <= 1
    assert r["reading"] and "exploratory" in r["caveat"]


def test_condition_effect_errors(tools):
    with pytest.raises(ToolError, match="metric"):
        tools.condition_effect("qwen3-8b-q4@ollama", metric="speed")
    with pytest.raises(ToolError, match="no results"):
        tools.condition_effect("gpt-5@nowhere")


def test_layer_gap_compares_network_with_application(tools):
    r = tools.layer_gap("qwen3-8b-q4@ollama")
    g = r["groups"]
    assert g["application"]["runs"] == 20 and g["network"]["runs"] == 8
    assert g["hardware"]["runs"] == 12
    # RQ2 counts the hardware cases as network: 20 vs 20.
    both = g["network_and_hardware"]
    assert both["runs"] == 20
    gap = both["layer_accuracy"] - g["application"]["layer_accuracy"]
    assert r["gap_network_minus_application"] == round(gap, 4)
    assert 0 <= r["fisher_exact_p"] <= 1 and "reliably" not in r["reading"]
    assert "Holm" in r["caveat"]
    pooled = tools.layer_gap("qwen3-8b-q4@ollama", condition="all")
    assert pooled["groups"]["network"]["runs"] == 32 and "too small" in pooled["caveat"]
    assert "no significance reading" in pooled["reading"]


def test_fisher_exact_matches_known_values():
    from rootline_mcp.stats import fisher_exact

    assert fisher_exact(1, 9, 11, 3) == 0.0028  # classic tea-tasting style table
    assert fisher_exact(3, 1, 1, 3) == 0.4857
    assert fisher_exact(0, 0, 5, 5) == 1.0


def test_condition_effect_uses_snapshots_common_to_all_conditions(tools):
    # The mock Groq results are partial (150 of 168 jobs), so conditions cover
    # different snapshots; every comparison must use the same shared set.
    r = tools.condition_effect("gpt-oss-120b@groq")
    n = r["common_snapshots"]
    assert 0 < n < 42 and n <= min(r["snapshots_per_condition"].values())
    assert all(s["paired_snapshots"] == n for s in r["combined_vs_each"])
    assert len({s["combined_rate"] for s in r["combined_vs_each"]}) == 1


def test_either_end_only_raises_link_fault_scores(tools):
    off = tools.score_summary(group_by=["model", "fault"])["rows"]
    eth = tools.score_summary(group_by=["model", "fault"], link_rule="either_end")
    assert eth["link_rule"] == "either_end" and "Exploratory" in eth["link_rule_note"]
    key = {(r["model"], r["fault"]): r for r in off}
    from rootline_mcp.catalog import EDGES

    raised = 0
    for r in eth["rows"]:
        o = key[(r["model"], r["fault"])]
        if r["fault"] in EDGES:
            assert r["top1"] >= o["top1"] and r["top3"] >= o["top3"]
            raised += r["top1"] > o["top1"]
        else:
            assert (r["top1"], r["top3"]) == (o["top1"], o["top3"])
    assert raised > 0  # mock wrong answers sometimes blame checkout with network_latency
    with pytest.raises(ToolError, match="p0"):
        tools.score_summary(link_rule="either_end", perturbation="p1")
    with pytest.raises(ToolError, match="link_rule"):
        tools.score_summary(link_rule="nearby")


def test_names_edge_end():
    import json

    from rootline_mcp.outputs import names_edge_end

    raw = json.dumps(
        {
            "hypotheses": [
                {"rank": 2, "service": "Payment", "category": "network-latency"},
                {"rank": 1, "service": "cart", "category": "error"},
            ]
        }
    )
    ends = ("checkout", "payment")
    assert not names_edge_end(raw, ends, "network_latency", 1)
    assert names_edge_end(raw, ends, "network_latency", 3)
    assert not names_edge_end(raw, ends, "network_reset", 3)
    assert not names_edge_end('{"abstain": true}', ends, "network_latency", 3)
    assert not names_edge_end("not json", ends, "network_latency", 3)


def test_either_end_ignores_unparsed_answers():
    import json

    from rootline_mcp.tools import _rescore_either_end

    raw = json.dumps(
        {"hypotheses": [{"rank": 1, "service": "checkout", "category": "network_latency"}]}
    )
    df = pl.DataFrame(
        {
            "raw_output": [raw, raw],
            "fault": ["toxiLatency", "toxiLatency"],
            "parsed_ok": [True, False],
            "top1": [False, False],
            "top3": [False, False],
        }
    )
    out = _rescore_either_end(df)
    assert out["top1"].to_list() == [True, False]
    assert out["top3"].to_list() == [True, False]


def test_hardest_snapshots_ranks_by_share_right(tools):
    r = tools.hardest_snapshots(limit=5)
    assert r["snapshots"] == 42 and len(r["hardest"]) == 5
    rates = [x["rate"] for x in r["hardest"]]
    assert rates == sorted(rates)
    assert r["hardest"][0]["rate"] <= r["easiest"][0]["rate"]
    assert r["never_right"] == sum(
        1 for x in tools.hardest_snapshots(limit=42)["hardest"] if x["right"] == 0
    )
    with pytest.raises(ToolError, match="metric"):
        tools.hardest_snapshots(metric="parsed_ok")


def test_snapshot_brief_lists_runs_for_one_snapshot(tools):
    hard = tools.hardest_snapshots(limit=1)["hardest"][0]
    r = tools.snapshot_brief(hard["snapshot"])
    assert r["fault"] == hard["fault"] and r["fault_group"] == hard["fault_group"]
    assert r["runs"] == hard["runs"] == len(r["results"])
    assert r["top1_right"] == hard["right"] == len(r["right_by"])
    assert all("blamed" in x for x in r["results"])
    with pytest.raises(ToolError, match="No scored runs"):
        tools.snapshot_brief("nope-r0")


def test_calibration_bins_and_ece(tools):
    r = tools.calibration("qwen3-8b-q4@ollama", condition="all")
    filled = [b for b in r["bins"] if b["answers"]]
    assert sum(b["answers"] for b in r["bins"]) == r["answers"] > 0
    ece = sum(b["answers"] / r["answers"] * abs(b["gap"]) for b in filled)
    assert abs(ece - r["expected_calibration_error"]) < 1e-3
    assert 0 <= r["expected_calibration_error"] <= 1
    assert abs(r["overconfidence"] - (r["mean_confidence"] - r["top1_accuracy"])) < 1e-3
    with pytest.raises(ToolError, match="bins"):
        tools.calibration("qwen3-8b-q4@ollama", bins=1)


def test_blame_map_counts_top_hypotheses(tools):
    r = tools.blame_map("qwen3-8b-q4@ollama", condition="all")
    assert r["faults"]
    for f in r["faults"]:
        shares = [b["share"] for b in f["most_blamed"]]
        assert shares == sorted(shares, reverse=True) and sum(shares) <= 1.0001
        assert len(f["most_blamed"]) <= 3
    total = sum(f["runs"] for f in r["faults"])
    assert total == tools._filter(tools._runs(), ["qwen3-8b-q4@ollama"]).height


def test_calibration_bin_labels_are_precise(tools):
    r = tools.calibration("qwen3-8b-q4@ollama", condition="all", bins=6)
    assert r["bins"][0]["bin"] == "0-0.1667"


def test_cost_speed_tokens_latency_and_quota(tools):
    r = tools.cost_speed()
    rows = r["by_model_and_condition"]
    assert rows and all(x["median_latency_ms"] <= x["p90_latency_ms"] for x in rows)
    q = {x["model"]: x for x in r["free_tier"]}
    groq = q["gpt-oss-120b@groq"]
    by_tokens = 195_000 / groq["mean_tokens_per_run"]
    assert groq["limited_by"] == ("by_daily_tokens" if by_tokens < 950 else "by_daily_requests")
    assert abs(groq["runs_per_day_on_free_tier"] - min(by_tokens, 950)) < 2
    assert q["qwen3-8b-q4@ollama"]["limited_by"] == "no daily cap"


def test_actions_fit_true_layer(tools):
    r = tools.actions("qwen3-8b-q4@ollama", condition="all")
    assert sum(a["times"] for a in r["actions_chosen"]) == r["answers"] > 0
    # The mock always restarts, which acts on the application layer only.
    assert r["actions_chosen"][0]["action"] == "restart"
    g = r["fits_by_fault_group"]
    assert g["application"]["fits"] == 1.0
    assert g.get("network", {"fits": 0.0})["fits"] == 0.0
    assert g.get("hardware", {"fits": 0.0})["fits"] == 0.0


def test_action_layer_table_covers_harness_actions():
    from rootline_mcp.tools import ACTION_LAYER

    assert set(ACTION_LAYER) == {"restart", "disable_feature", "clear_network_fault", "no_action"}


def test_perturbation_effect_pairs_p0_with_p1(tools, monkeypatch):
    with pytest.raises(ToolError, match="no p1"):
        tools.perturbation_effect("qwen3-8b-q4@ollama")
    real = tools._runs
    base = real()
    # Fake p1: same runs with names hidden, and every top-1 hit lost.
    p1 = base.filter(pl.col("model_id") == "qwen3-8b-q4@ollama").with_columns(
        pl.lit("p1").alias("perturbation"),
        pl.lit(False).alias("top1"),
        (pl.col("run_id") + "-p1").alias("run_id"),
    )
    monkeypatch.setattr(tools, "_runs", lambda source="all": pl.concat([base, p1]))
    r = tools.perturbation_effect("qwen3-8b-q4@ollama")
    assert r["paired_runs"] == 42 and r["p1_rate"] == 0.0
    assert r["only_p1_right"] == 0 and r["only_p0_right"] == round(r["p0_rate"] * 42)
    assert r["drop_p0_minus_p1"] == r["p0_rate"]


def test_markdown_format_on_summary_and_compare(tools):
    with pytest.raises(ToolError, match="format must be"):
        tools.score_summary(format="html")
    plain = tools.score_summary()
    assert "markdown" not in plain
    r = tools.score_summary(format="markdown")
    lines = r["markdown"].splitlines()
    assert lines[0].startswith("| Model | Condition | Runs | Top-1 |")
    assert len(lines) == 2 + len(r["rows"])
    assert all(line.count("|") == lines[0].count("|") for line in lines)
    c = tools.compare_models("gpt-oss-120b@groq", "qwen3-8b-q4@ollama", format="markdown")
    assert f"{c['paired_snapshots']} paired snapshots" in c["markdown"]
    assert f"| gpt-oss-120b@groq right | {c['both_right']} | {c['only_a_right']} |" in c["markdown"]


def test_cost_speed_skips_runs_without_token_counts(tools, monkeypatch):
    base = tools._runs()
    groq = pl.col("model_id") == "gpt-oss-120b@groq"
    known = base.filter(groq)
    mean = (known["prompt_tokens"] + known["completion_tokens"]).mean()
    # Half the groq runs lose their token counts: the estimate must not fall.
    idx = pl.int_range(pl.len()).over("model_id")
    patched = base.with_columns(
        pl.when(groq & (idx % 2 == 0))
        .then(None)
        .otherwise(pl.col("prompt_tokens"))
        .alias("prompt_tokens")
    )
    monkeypatch.setattr(tools, "_runs", lambda source="all": patched)
    q = {x["model"]: x for x in tools.cost_speed()["free_tier"]}["gpt-oss-120b@groq"]
    assert q["runs_with_token_counts"] == f"{known.height // 2} of {known.height}"
    assert abs(q["mean_tokens_per_run"] - mean) / mean < 0.2
    none = base.with_columns(
        pl.when(groq).then(None).otherwise(pl.col("prompt_tokens")).alias("prompt_tokens")
    )
    monkeypatch.setattr(tools, "_runs", lambda source="all": none)
    q = {x["model"]: x for x in tools.cost_speed()["free_tier"]}["gpt-oss-120b@groq"]
    assert q["runs_per_day_on_free_tier"] is None
    assert q["limited_by"] == "token counts missing"


def test_perturbation_effect_pooled_is_descriptive(tools, monkeypatch):
    base = tools._runs()
    p1 = base.filter(pl.col("model_id") == "qwen3-8b-q4@ollama").with_columns(
        pl.lit("p1").alias("perturbation"),
        pl.lit(False).alias("top1"),
        (pl.col("run_id") + "-p1").alias("run_id"),
    )
    monkeypatch.setattr(tools, "_runs", lambda source="all": pl.concat([base, p1]))
    r = tools.perturbation_effect("qwen3-8b-q4@ollama", condition="all")
    assert r["paired_runs"] > 42
    assert r["mcnemar_exact_p"] is None and r["reading"].startswith("Descriptive only")


def test_status_summary(tools):
    st = tools.status()
    assert st["mode"].startswith("mock") and st["version"]
    runs = {r["model"]: r["runs"] for r in st["scored_runs"]}
    assert sum(runs.values()) == tools._runs().height
    assert all(0 <= q["percent_done"] <= 100 for q in st["queues"])


def test_status_html_escapes():
    from rootline_mcp.server import _status_html

    html = _status_html(
        {
            "version": "1",
            "mode": "live",
            "checked_at": "now",
            "last_data_update": None,
            "queues": [],
            "scored_runs": [{"model": "<b>x</b>", "runs": 1}],
        }
    )
    assert "&lt;b&gt;x&lt;/b&gt;" in html and "none yet" in html and "No queues found" in html


def test_warm_up_fills_and_never_raises(tools, monkeypatch):
    w = tools.warm_up()
    assert w["state"] == "done" and w["runs"] == tools._runs().height
    assert tools.status()["warm_up"] is w

    def boom(source="all"):
        raise RuntimeError("hub down")

    monkeypatch.setattr(tools.store, "runs", boom)
    w = tools.warm_up()
    assert w["state"] == "failed" and "hub down" in w["error"]


def test_warm_up_setting():
    from rootline_mcp.config import Settings

    assert Settings.from_env({}).warm_up is True
    assert Settings.from_env({"ROOTLINE_WARM_UP": "0"}).warm_up is False


def test_fault_breakdown_worst_first(tools):
    with pytest.raises(ToolError, match="metric must be"):
        tools.fault_breakdown("qwen3-8b-q4@ollama", metric="parsed_ok")
    r = tools.fault_breakdown("qwen3-8b-q4@ollama")
    f = r["faults"]
    df = tools._filter(tools._runs(), ["qwen3-8b-q4@ollama"])
    total = df.filter(pl.col("fault") != "healthy").height
    assert sum(x["runs"] for x in f) == total
    rates = [x["rate"] for x in f]
    assert rates == sorted(rates)
    assert set(r["never_right"]) == {x["fault"] for x in f if x["right"] == 0}
    assert "healthy" not in {x["fault"] for x in f}
    assert r["healthy_false_alarms"] is None or " of " in r["healthy_false_alarms"]
    one = f[0]
    assert sum(int(v.split(" of ")[1]) for v in one["by_condition"].values()) == one["runs"]


def test_evidence_check(tools):
    r = tools.evidence_check("qwen3-8b-q4@ollama")
    o = r["overall"]
    assert o["answers"] == sum(c["answers"] for c in r["by_condition"])
    assert o["cited_any"] <= o["answers"]
    assert o["mean_validity"] is None or 0 <= o["mean_validity"] <= 1
    assert {c["condition"] for c in r["by_condition"]} <= {"metrics", "traces", "logs", "combined"}
    with pytest.raises(ToolError):
        tools.evidence_check("qwen3-8b-q4@ollama", perturbation="p9")


def test_progress_history(tools):
    with pytest.raises(ToolError, match="days must be"):
        tools.progress_history(days=0)
    r = tools.progress_history(days=90)
    assert r["models"]
    for m in r["models"]:
        assert m["done_in_window"] == sum(d["done"] for d in m["done_by_day"])
        assert m["active_days"] == len(m["done_by_day"])
        if m["left"] and m["pace_per_day"]:
            assert m["days_left_at_pace"] == round(m["left"] / m["pace_per_day"], 1)
    with pytest.raises(ToolError, match="no queue"):
        tools.progress_history(model="nope@none")


def test_score_summary_csv(tools):
    import csv as _csv

    r = tools.score_summary(format="csv")
    rows = list(_csv.DictReader(r["csv"].splitlines()))
    assert len(rows) == len(r["rows"])
    assert {"model", "condition", "top1", "top1_95ci_low", "top1_95ci_high"} <= set(rows[0])
    assert "top1_95ci" not in rows[0]
    with pytest.raises(ToolError, match="json or markdown"):
        tools.compare_models("qwen3-8b-q4@ollama", "qwen3-8b-q4@ollama", format="csv")


def test_progress_history_stall_ignores_window(tools, monkeypatch):
    import dataclasses

    from rootline_mcp import tools as tmod

    now = tmod.datetime.now(tmod.UTC).timestamp()
    real = tools.store.queues

    def fake():
        qs = real()
        return [
            dataclasses.replace(q, done_times=[(m, now - 86400) for m, _ in q.done_times])
            for q in qs
        ]

    monkeypatch.setattr(tools.store, "queues", fake)
    r = tools.progress_history(days=1)
    assert not any(m["stalled"] for m in r["models"])
