# Changelog

One line per change, newest first. The daily feature routine adds to this.

## Unreleased

- 2026-12-06: `format="csv"` on score_summary for spreadsheets (the interval becomes low and high columns). progress_history now checks the last 3 days for a stall whatever the window (from review).
- 2026-12-05: `rootline_progress_history` shows jobs finished per day from the queues, the pace, days left at that pace and stalled queues.
- 2026-12-04: `rootline_evidence_check` shows how often cited evidence belongs to the true root-cause service, by condition. fault_breakdown now leaves healthy snapshots out of the fault list and reports them as false alarms (from review).
- 2026-12-03: `rootline_fault_breakdown` shows hit rate per fault type, worst first, and which faults a model never gets.
- 2026-12-02: background cache warm-up at start (`ROOTLINE_WARM_UP`, on by default), shown on the status page. Five new ideas added to DAILY.md.
- 2026-12-01: `/status` page (behind the token) with the version, newest queue update, queue progress and scored runs per model.
- 2026-11-30: `patches/rootline-partial-runs.patch` (not applied) adds conditions, incidents and p1 to the Rootline scoring script and workflow; with `ROOTLINE_GITHUB_PARTIAL=1` start_run sends them. A p1 run on GitHub without the patch now errors instead of scoring p0.
- 2026-11-29: MCP resources for the fault catalog and the latest results table, and a `weekly_benchmark_report` prompt. perturbation_effect no longer gives a p-value when conditions are pooled.
- 2026-11-28: `format="markdown"` on score_summary and compare_models adds a table ready to paste into the paper or README. cost_speed now skips runs with missing token counts in its free-tier estimate.
- 2026-11-27: `rootline_perturbation_effect` compares real and anonymised service names on the same snapshots (RQ3 groundwork).

- 2026-11-26: `rootline_actions` shows which remediation actions a model picks and how often they act on the true fault's layer.

- 2026-11-25: `rootline_cost_speed` shows tokens and latency per model and condition, and how many runs a day each free tier allows.

- 2026-11-24: `rootline_blame_map` shows what a model blamed most often for each fault. Calibration bin labels now show exact edges (from review).

- 2026-11-23: `rootline_calibration` compares a model's stated confidence with its top-1 accuracy, with expected calibration error.

- 2026-11-22: `rootline_snapshot_brief` shows one snapshot's fault, group and every run's result. Readings now say "no statistically significant difference" instead of implying there is none (from review).

- 2026-11-21: `rootline_hardest_snapshots` ranks snapshots by how many runs got them right. Fixes from review: either-end scoring skips answers the harness couldn't parse; `rootline_layer_gap` counts hardware cases as network like the paper's RQ2, calls its p-value unadjusted, and gives no significance reading when conditions are pooled.

- 2026-11-20: `link_rule="either_end"` on `rootline_score_summary`: exploratory rescoring
  that accepts either end of a broken link for link faults.
- 2026-11-19: `rootline_layer_gap`: layer accuracy on network vs application faults with
  Fisher's exact test (RQ2).
- 2026-11-18: `rootline_condition_effect`: combined evidence vs each single signal,
  paired on the snapshots all four conditions share, with McNemar's exact test against
  the best single signal (RQ1).

## 0.1.0 (2026-11-18)

- First version: 9 tools (overview, list_models, start_run, run_status, list_failures,
  merge_results, score_summary, compare_models, show_cases), GitHub Actions and local run
  backends, Hugging Face and local data sources, mock mode, token-protected HTTP endpoint.
