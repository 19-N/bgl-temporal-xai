"""Build RESULTS_INDEX.md from persisted project results and dataset files."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOT_FOUND = object()
ROWS: list[dict[str, str]] = []


def load_json(relative_path: str) -> Any:
    path = ROOT / relative_path
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))

    compact_root = ROOT / "results_snapshot_compact"
    compact_json = compact_root / Path(relative_path).name
    if compact_json.is_file():
        return json.loads(compact_json.read_text(encoding="utf-8"))

    compact_gzip = compact_root / "large" / f"{Path(relative_path).name}.gz"
    if compact_gzip.is_file():
        with gzip.open(compact_gzip, "rt", encoding="utf-8") as source:
            return json.load(source)
    return NOT_FOUND


def at_path(value: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return value
    for part in pointer.strip("/").split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return NOT_FOUND
    return value


def display(value: Any) -> str:
    if value is NOT_FOUND:
        return "NOT VERIFIED"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if value is None:
        return "null"
    return str(value)


def add(
    claim_id: str,
    claim: str,
    source: str,
    field_path: str,
    value: Any,
) -> None:
    ROWS.append(
        {
            "id": claim_id,
            "claim": claim,
            "source": source,
            "field": field_path,
            "value": display(value),
        }
    )


def add_json(
    claim_id: str,
    claim: str,
    source: str,
    pointer: str,
    document: Any | None = None,
) -> Any:
    data = document if document is not None else load_json(source)
    value = at_path(data, pointer) if data is not NOT_FOUND else NOT_FOUND
    add(claim_id, claim, source, pointer, value)
    return value


def scan_empty_messages() -> None:
    for split in ("train", "val", "test"):
        raw_rel = f"data/processed/splits/{split}_raw.parquet"
        windows_rel = f"data/processed/windows/{split}_windows.parquet"
        raw_path = ROOT / raw_rel
        windows_path = ROOT / windows_rel
        if not raw_path.is_file():
            add(f"empty-{split}-messages", f"{split} raw empty-message count", raw_rel, "content where stripped value is empty", NOT_FOUND)
            add(f"empty-{split}-windows", f"{split} windows containing an empty message", windows_rel, "windows with any empty message", NOT_FOUND)
            continue

        raw = pd.read_parquet(raw_path, columns=["chrono_idx", "content"])
        empty_by_chrono = {
            int(row.chrono_idx): (
                pd.isna(row.content) or str(row.content).strip() == ""
            )
            for row in raw.itertuples(index=False)
        }
        add(
            f"empty-{split}-messages",
            f"{split} raw empty-message count",
            raw_rel,
            "computed: count(content is null or stripped content is empty)",
            sum(empty_by_chrono.values()),
        )
        if not windows_path.is_file():
            add(
                f"empty-{split}-windows",
                f"{split} windows containing an empty message",
                windows_rel,
                "computed from start_chrono_idx/end_chrono_idx and raw content",
                NOT_FOUND,
            )
            continue
        windows = pd.read_parquet(
            windows_path,
            columns=["start_chrono_idx", "end_chrono_idx"],
        )
        window_count = 0
        for row in windows.itertuples(index=False):
            if any(
                empty_by_chrono.get(index, False)
                for index in range(int(row.start_chrono_idx), int(row.end_chrono_idx) + 1)
            ):
                window_count += 1
        add(
            f"empty-{split}-windows",
            f"{split} windows containing an empty message",
            windows_rel,
            "computed from start_chrono_idx/end_chrono_idx and raw content",
            window_count,
        )


def mixed_window_claims() -> None:
    source = "data/processed/parsed/mixed_window_runs.json"
    runs = load_json(source)
    density_source = "data/processed/window_density_analysis.json"
    density = load_json(density_source)
    density_splits = (
        {item.get("split"): item for item in density.get("localization", [])}
        if isinstance(density, dict)
        else {}
    )
    for split in ("train", "val", "test"):
        add_json(
            f"mixed-{split}-count",
            f"{split} mixed-window count",
            source,
            f"/{split}/count",
            runs,
        )
        mixed = density_splits.get(split, NOT_FOUND)
        for metric in ("expected_random_hr1", "expected_random_hr3"):
            value = at_path(mixed, f"/mixed_windows/{metric}")
            add(
                f"mixed-{split}-{metric}",
                f"{split} mixed-window analytic random baseline {metric}",
                density_source,
                f"/localization[split={split}]/mixed_windows/{metric}",
                value,
            )


def utr_claims() -> None:
    source = "data/processed/phase2_metadata.json"
    data = load_json(source)
    for split in ("val", "test"):
        base = f"/utr/{split}"
        add_json(f"utr-{split}-events", f"{split} unseen-template UTR event count", source, f"{base}/unseen_events_including_empty", data)
        add_json(f"utr-{split}-rate", f"{split} unseen-template UTR event rate", source, f"{base}/utr_events_including_empty", data)
        bins = at_path(data, f"{base}/utr_events_by_time_bin")
        if isinstance(bins, list) and bins and all(
            isinstance(item, dict) and "utr_events" in item for item in bins
        ):
            peak = max(bins, key=lambda item: item.get("utr_events", float("-inf")))
            add(
                f"utr-{split}-peak-bin",
                f"{split} peak unseen-template time bin",
                source,
                f"{base}/utr_events_by_time_bin (maximum utr_events)",
                peak,
            )
        else:
            add(f"utr-{split}-peak-bin", f"{split} peak unseen-template time bin", source, f"{base}/utr_events_by_time_bin", NOT_FOUND)


def phase3c_claims() -> None:
    source = "data/processed/phase3c_metrics.json"
    data = load_json(source)
    if data is NOT_FOUND:
        add("phase3c-status", "Phase 3c saved metrics", source, "/", NOT_FOUND)
        return

    for split in ("val", "test"):
        for variant in ("ID", "TOK"):
            base = f"/results/{split}/mixed_primary/{variant}/all_windows"
            summary_path = f"{base}/metric_summaries"
            summaries = at_path(data, summary_path)
            for method in ("ATT", "LOO"):
                for metric in ("HR@1", "HR@3", "HR@5", "MRR"):
                    for tie_mode in ("earlier_position", "analytic_random", "improvement_over_random"):
                        key = f"localization|{method}|{tie_mode}|{metric}"
                        add(
                            f"p3c-{split}-{variant}-{method}-{tie_mode}-{metric}",
                            f"Phase 3c {split} {variant} {method} {tie_mode} {metric}",
                            source,
                            f"{summary_path}/{key}",
                            at_path(summaries, f"/{key}"),
                        )
                for k in (1, 3, 5):
                    for strategy in ("method_topk", "random_k", "oracle_first_anomalous"):
                        for faith_metric in ("comprehensiveness", "sufficiency"):
                            key = f"faithfulness|{method}|{k}|{strategy}|{faith_metric}"
                            add(
                                f"p3c-{split}-{variant}-{method}-k{k}-{strategy}-{faith_metric}",
                                f"Phase 3c {split} {variant} {method} k={k} {strategy} {faith_metric}",
                                source,
                                f"{summary_path}/{key}",
                                at_path(summaries, f"/{key}"),
                            )

            for population in ("no_empty", "detected"):
                p = f"/results/{split}/mixed_primary/{variant}/{population}/metric_summaries"
                add_json(
                    f"p3c-{split}-{variant}-{population}-summary",
                    f"Phase 3c {split} {variant} {population} population metric summaries",
                    source,
                    p,
                    data,
                )

            if split == "test":
                for stratum in ("A", "B", "C"):
                    add_json(
                        f"p3c-test-{variant}-stratum-{stratum}",
                        f"Phase 3c test {variant} Drain stratum {stratum} counts and summaries",
                        source,
                        f"/results/test/mixed_primary/{variant}/strata/{stratum}",
                        data,
                    )

            loo_empty_path = f"/results/{split}/mixed_primary/{variant}/all_windows/metric_summaries"
            loo_empty = at_path(data, loo_empty_path)
            loo_empty_values = (
                {
                    key: value
                    for key, value in loo_empty.items()
                    if key.startswith(("localization|LOO_EMPTY|", "faithfulness|LOO_EMPTY|"))
                }
                if isinstance(loo_empty, dict)
                else NOT_FOUND
            )
            if not loo_empty_values:
                loo_empty_values = NOT_FOUND
            add(
                f"p3c-{split}-{variant}-loo-empty",
                f"Phase 3c {split} {variant} LOO-EMPTY seed-42 sensitivity",
                source,
                f"computed LOO_EMPTY-only metrics from {loo_empty_path}",
                loo_empty_values,
            )

    ties = data.get("all_unit_tie_shares", {})
    if isinstance(ties, dict) and ties:
        for unit, populations in ties.items():
            mixed = populations.get("mixed_primary", {}) if isinstance(populations, dict) else {}
            for method in ("ATT", "LOO", "LOO_EMPTY", "RAND"):
                add(
                    f"tie-{unit.replace('/', '-')}-{method}",
                    f"Full-tie and top-1-tie shares for {unit} {method}",
                    source,
                    f"/all_unit_tie_shares/{unit}/mixed_primary/{method}",
                    mixed.get(method, NOT_FOUND),
                )
    else:
        add("tie-shares", "Phase 3c tie shares", source, "/all_unit_tie_shares", NOT_FOUND)

    for variant in ("ID", "TOK"):
        pointer = f"/results/test/all_positive_reference_seed42/{variant}/all_windows/metric_summaries"
        summary = at_path(data, pointer)
        selected = (
            {
                key: value
                for key, value in summary.items()
                if key.startswith(("localization|ATT|", "localization|LOO|", "faithfulness|ATT|", "faithfulness|LOO|"))
            }
            if isinstance(summary, dict)
            else NOT_FOUND
        )
        if not selected:
            selected = NOT_FOUND
        add(
            f"p3c-all-positive-{variant}",
            f"Phase 3c test all-positive single-seed reference for {variant}",
            source,
            f"computed selected ATT/LOO metrics from {pointer}",
            selected,
        )


def build_rows() -> None:
    phase1_source = "data/processed/phase1_metadata.json"
    phase1 = load_json(phase1_source)
    add_json("bgl-total", "BGL parsed message total", phase1_source, "/inspection_report/total_lines", phase1)
    add_json("bgl-valid", "BGL valid parsed messages", phase1_source, "/inspection_report/valid_lines", phase1)
    add_json("bgl-malformed", "BGL malformed or empty raw lines", phase1_source, "/inspection_report/malformed_or_empty_lines", phase1)
    add_json("bgl-normal", "BGL normal message count", phase1_source, "/inspection_report/normal_messages", phase1)
    add_json("bgl-anomaly", "BGL anomalous message count", phase1_source, "/inspection_report/anomalous_messages", phase1)
    add_json("bgl-anomaly-ratio", "BGL overall message anomaly ratio", phase1_source, "/inspection_report/overall_message_anomaly_ratio", phase1)
    for split in ("train", "val", "test"):
        add_json(f"split-{split}-rows", f"{split} chronological split row count", phase1_source, f"/split_verification/split_stats/{split}/rows", phase1)
        add_json(f"split-{split}-ratio", f"{split} realized chronological split fraction", phase1_source, f"/split_verification/split_stats/{split}/fraction", phase1)
        add_json(f"split-{split}-message-anomaly-ratio", f"{split} message anomaly ratio", phase1_source, f"/split_verification/split_stats/{split}/message_anomaly_ratio", phase1)
    for boundary in ("train_val", "val_test"):
        add_json(f"cut-{boundary}", f"{boundary} cut adjustment and timestamp tie", phase1_source, f"/split_verification/cut_adjustments/{boundary}", phase1)
        add_json(f"tie-{boundary}", f"{boundary} boundary timestamp tie record", phase1_source, f"/boundary_timestamp_tie_{boundary}", phase1)

    scan_empty_messages()
    mixed_window_claims()

    phase2_source = "data/processed/phase2_metadata.json"
    phase2 = load_json(phase2_source)
    add_json("drain-config", "Frozen Drain3 configuration and masks", phase2_source, "/drain_config", phase2)
    add_json("drain-templates", "Drain3 learned template count", phase2_source, "/n_templates", phase2)
    add_json("drain-fit-seconds", "Drain3 train fitting runtime in seconds", phase2_source, "/train_fit_runtime_seconds", phase2)
    utr_claims()

    novelty_source = "data/processed/phase2b_diagnostics.json"
    novelty = load_json(novelty_source)
    for split in ("val", "test"):
        for field in ("share_message_unseen_token", "share_full_masked_string_unseen", "mean_fraction_unseen_tokens"):
            add_json(
                f"token-novelty-{split}-{field}",
                f"Parser-independent token novelty on {split}: {field}",
                novelty_source,
                f"/parser_independent_novelty/splits/{split}/{field}",
                novelty,
            )

    baseline_source = "data/processed/phase3a_metrics.json"
    baselines = load_json(baseline_source)
    for method in ("R1_template_counts", "R2_hashed_tfidf", "template_majority_lookup", "all_normal"):
        for metric in ("f1", "auprc"):
            add_json(
                f"phase3a-{method}-test-{metric}",
                f"Phase 3a {method} test {metric} and saved confidence interval",
                baseline_source,
                f"/results/{method}/test/all_windows/{metric}",
                baselines,
            )
    for variant in ("ID", "TOK"):
        for metric in ("f1", "auprc"):
            add_json(
                f"phase3b-{variant}-test-{metric}",
                f"Phase 3b {variant} test {metric} and 95% confidence interval",
                "data/processed/phase3b_metrics.json",
                f"/seed_averaged/{variant}/test/all_windows/{metric}",
            )
    p3b_source = "data/processed/phase3b_metrics.json"
    p3b = load_json(p3b_source)
    for metric in ("f1", "auprc"):
        id_value = at_path(p3b, f"/seed_averaged/ID/test/all_windows/{metric}")
        tok_value = at_path(p3b, f"/seed_averaged/TOK/test/all_windows/{metric}")
        if isinstance(id_value, (int, float)) and isinstance(tok_value, (int, float)):
            difference = id_value - tok_value
        else:
            difference = NOT_FOUND
        add(
            f"phase3b-ID-minus-TOK-{metric}",
            f"Phase 3b paired ID minus TOK test {metric} difference and CI",
            p3b_source,
            f"computed from seed_averaged ID/TOK test all_windows {metric}; CI from /paired_test_id_vs_tok/{metric}_difference_ci95",
            {
                "difference_ID_minus_TOK": difference,
                "paired_bootstrap_ci95": at_path(p3b, f"/paired_test_id_vs_tok/{metric}_difference_ci95"),
            }
            if difference is not NOT_FOUND
            else NOT_FOUND,
        )
    for stratum in ("A", "B", "C"):
        add_json(
            f"phase3b-stratum-{stratum}",
            f"Phase 3b test paired ID/TOK differences in Drain stratum {stratum}",
            p3b_source,
            f"/paired_test_id_vs_tok/strata/{stratum}",
            p3b,
        )
        for method in ("R1_template_counts", "R2_hashed_tfidf"):
            add_json(
                f"phase3a-stratum-{stratum}-{method}",
                f"Phase 3a test {method} metrics in Drain stratum {stratum}",
                baseline_source,
                f"/results/{method}/test/strata/{stratum}",
                baselines,
            )

    phase3c_claims()


def write_index() -> int:
    ROWS.clear()
    build_rows()
    output = ROOT / "RESULTS_INDEX.md"
    lines = [
        "# Results index",
        "",
        "Generated from persisted project metadata, metrics, and local split/window Parquet files by `tools/build_results_index.py`. No model or explanation computation is performed.",
        "",
        "| ID | Claim (plain English) | Source file | Field/path inside the file | Value |",
        "|---|---|---|---|---|",
    ]
    for row in ROWS:
        values = [row["id"], row["claim"], row["source"], row["field"], row["value"]]
        lines.append("| " + " | ".join(value.replace("|", "\\|").replace("\n", " ") for value in values) + " |")
    not_verified = [row for row in ROWS if row["value"] == "NOT VERIFIED"]
    lines.extend(["", f"Rows: {len(ROWS)}. NOT VERIFIED rows: {len(not_verified)}.", ""])
    output.write_text("\n".join(lines), encoding="utf-8")
    for row in not_verified:
        print(f"NOT VERIFIED: {row['id']} — {row['source']} {row['field']}")
    print(f"Wrote {output.relative_to(ROOT)}: {len(ROWS)} claims; {len(not_verified)} NOT VERIFIED.")
    return len(not_verified)


if __name__ == "__main__":
    write_index()
