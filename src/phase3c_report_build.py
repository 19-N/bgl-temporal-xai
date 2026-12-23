import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
WINDOWS = DATA / "windows"
PARSED = DATA / "parsed"
SPLITS = DATA / "splits"
FIGURES = ROOT / "reports" / "figures"
METRICS_PATH = DATA / "phase3c_metrics.json"
VARIANTS = ("ID", "TOK")
SEEDS = (42, 43, 44)
SPLIT_NAMES = ("val", "test")
STRATA = ("A", "B", "C")


def finite_mean(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(values)) if values else None


def bootstrap_mean_ci(values, resamples=1000, seed=42):
    values = np.asarray(
        [float(value) for value in values if value is not None and np.isfinite(value)],
        dtype="float64",
    )
    if len(values) == 0:
        return {"ci95_low": None, "ci95_high": None}
    rng = np.random.RandomState(seed)
    estimates = [
        float(np.mean(values[rng.randint(0, len(values), size=len(values))]))
        for _ in range(resamples)
    ]
    return {
        "ci95_low": float(np.percentile(estimates, 2.5)),
        "ci95_high": float(np.percentile(estimates, 97.5)),
    }


def metric_stats(metric):
    ci = metric.get("ci95_seed_averaged", {}) if metric else {}
    return {
        "mean_across_seeds": metric.get("mean_across_seeds"),
        "sd_across_seeds": metric.get("sd_across_seeds"),
        "seed_averaged_mean": metric.get("seed_averaged_mean"),
        "ci95_low": ci.get("ci95_low"),
        "ci95_high": ci.get("ci95_high"),
        "window_count": metric.get("window_count"),
        "positive_count": metric.get("positive_count"),
    }


def cell_text(stats):
    mean = stats["mean_across_seeds"]
    sd = stats["sd_across_seeds"]
    low = stats["ci95_low"]
    high = stats["ci95_high"]
    if mean is None:
        return "NOT VERIFIED"
    if sd is None:
        return f"{mean:.4f} [CI {low:.4f}, {high:.4f}]"
    return f"{mean:.4f} +/- {sd:.4f} [CI {low:.4f}, {high:.4f}]"


def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_unit(variant, seed, split):
    path = DATA / f"phase3c_unit_metrics_{variant}_seed{seed}_{split}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def unit_rows(variant, seed, split, mixed_only=True):
    payload = load_unit(variant, seed, split)
    if payload is None:
        return []
    rows = payload["window_results"]
    if mixed_only:
        rows = [row for row in rows if row["is_mixed_primary"]]
    return rows


def aggregate_window_values(rows, key_builder):
    values = [key_builder(row) for row in rows]
    values = [value for value in values if value is not None and np.isfinite(value)]
    if not values:
        return None
    ci = bootstrap_mean_ci(values)
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "ci95_low": ci["ci95_low"],
        "ci95_high": ci["ci95_high"],
        "count": len(values),
    }


def localization_rows(metrics):
    rows = []
    for split in SPLIT_NAMES:
        mixed = metrics["results"][split]["mixed_primary"]
        for variant in VARIANTS:
            for scope in ("all_windows", "no_empty", "detected"):
                node = mixed[variant][scope]
                for method in ("ATT", "LOO"):
                    for metric_name in ("HR@1", "HR@3", "HR@5", "MRR"):
                        for mode in (
                            "earlier_position",
                            "analytic_random",
                            "improvement_over_random",
                        ):
                            key = f"localization|{method}|{mode}|{metric_name}"
                            if key not in node["metric_summaries"]:
                                continue
                            stats = metric_stats(node["metric_summaries"][key])
                            rows.append({
                                "table": "localization",
                                "split": split,
                                "population": "mixed_primary",
                                "variant": variant,
                                "scope": scope,
                                "stratum": "ALL",
                                "method": method,
                                "k": "",
                                "strategy": "",
                                "measure": mode,
                                "metric": metric_name,
                                **stats,
                            })
    return pd.DataFrame(rows)


def faithfulness_rows(metrics):
    rows = []
    for split in SPLIT_NAMES:
        mixed = metrics["results"][split]["mixed_primary"]
        for variant in VARIANTS:
            for scope in ("all_windows", "no_empty", "detected"):
                node = mixed[variant][scope]
                for method in ("ATT", "LOO"):
                    for k in ("1", "3", "5"):
                        for strategy in (
                            "method_topk",
                            "random_k",
                            "oracle_first_anomalous",
                        ):
                            for measure in ("comprehensiveness", "sufficiency"):
                                key = (
                                    f"faithfulness|{method}|{k}|{strategy}|{measure}"
                                )
                                if key not in node["metric_summaries"]:
                                    continue
                                stats = metric_stats(node["metric_summaries"][key])
                                rows.append({
                                    "table": "faithfulness",
                                    "split": split,
                                    "population": "mixed_primary",
                                    "variant": variant,
                                    "scope": scope,
                                    "stratum": "ALL",
                                    "method": method,
                                    "k": int(k),
                                    "strategy": strategy,
                                    "measure": measure,
                                    "metric": "",
                                    **stats,
                                })
    return pd.DataFrame(rows)


def strata_rows(metrics):
    localization = []
    faithfulness = []
    mixed = metrics["results"]["test"]["mixed_primary"]
    for variant in VARIANTS:
        for stratum in STRATA:
            for scope in ("all_windows", "no_empty", "detected"):
                node = mixed[variant]["strata"][stratum][scope]
                if "status" in node and node["status"] == "too few positives":
                    positive_count = node.get("positive_count")
                    window_count = node.get("window_count")
                    for method in ("ATT", "LOO"):
                        for metric_name in ("HR@1", "HR@3", "HR@5", "MRR"):
                            localization.append({
                                "table": "localization",
                                "split": "test",
                                "population": "mixed_primary",
                                "variant": variant,
                                "scope": scope,
                                "stratum": stratum,
                                "method": method,
                                "k": "",
                                "strategy": "",
                                "measure": "too_few",
                                "metric": metric_name,
                                "mean_across_seeds": None,
                                "sd_across_seeds": None,
                                "seed_averaged_mean": None,
                                "ci95_low": None,
                                "ci95_high": None,
                                "window_count": window_count,
                                "positive_count": positive_count,
                                "status": "too few positives",
                            })
                        for k in ("1", "3", "5"):
                            for strategy in (
                                "method_topk",
                                "random_k",
                                "oracle_first_anomalous",
                            ):
                                for measure in ("comprehensiveness", "sufficiency"):
                                    faithfulness.append({
                                        "table": "faithfulness",
                                        "split": "test",
                                        "population": "mixed_primary",
                                        "variant": variant,
                                        "scope": scope,
                                        "stratum": stratum,
                                        "method": method,
                                        "k": int(k),
                                        "strategy": strategy,
                                        "measure": measure,
                                        "metric": "",
                                        "mean_across_seeds": None,
                                        "sd_across_seeds": None,
                                        "seed_averaged_mean": None,
                                        "ci95_low": None,
                                        "ci95_high": None,
                                        "window_count": window_count,
                                        "positive_count": positive_count,
                                        "status": "too few positives",
                                    })
                    continue
                summaries = node["metric_summaries"]
                for method in ("ATT", "LOO"):
                    for metric_name in ("HR@1", "HR@3", "HR@5", "MRR"):
                        for mode in (
                            "earlier_position",
                            "analytic_random",
                            "improvement_over_random",
                        ):
                            key = f"localization|{method}|{mode}|{metric_name}"
                            if key not in summaries:
                                continue
                            stats = metric_stats(summaries[key])
                            localization.append({
                                "table": "localization",
                                "split": "test",
                                "population": "mixed_primary",
                                "variant": variant,
                                "scope": scope,
                                "stratum": stratum,
                                "method": method,
                                "k": "",
                                "strategy": "",
                                "measure": mode,
                                "metric": metric_name,
                                **stats,
                            })
                    for k in ("1", "3", "5"):
                        for strategy in (
                            "method_topk",
                            "random_k",
                            "oracle_first_anomalous",
                        ):
                            for measure in ("comprehensiveness", "sufficiency"):
                                key = (
                                    f"faithfulness|{method}|{k}|"
                                    f"{strategy}|{measure}"
                                )
                                if key not in summaries:
                                    continue
                                stats = metric_stats(summaries[key])
                                faithfulness.append({
                                    "table": "faithfulness",
                                    "split": "test",
                                    "population": "mixed_primary",
                                    "variant": variant,
                                    "scope": scope,
                                    "stratum": stratum,
                                    "method": method,
                                    "k": int(k),
                                    "strategy": strategy,
                                    "measure": measure,
                                    "metric": "",
                                    **stats,
                                })
    return pd.DataFrame(localization), pd.DataFrame(faithfulness)


def reference_rows(metrics):
    localization = []
    faithfulness = []
    mixed = metrics["results"]["test"]["all_positive_reference_seed42"]
    for variant in VARIANTS:
        for scope in ("all_windows", "no_empty", "detected"):
            node = mixed[variant][scope]
            summaries = node["metric_summaries"]
            for method in ("ATT", "LOO"):
                for metric_name in ("HR@1", "HR@3", "HR@5", "MRR"):
                    for mode in (
                        "earlier_position",
                        "analytic_random",
                        "improvement_over_random",
                    ):
                        key = f"localization|{method}|{mode}|{metric_name}"
                        if key not in summaries:
                            continue
                        stats = metric_stats(summaries[key])
                        localization.append({
                            "split": "test",
                            "population": "all_positive_reference_seed42",
                            "seed": 42,
                            "variant": variant,
                            "scope": scope,
                            "method": method,
                            "measure": mode,
                            "metric": metric_name,
                            **stats,
                        })
                for k in ("1", "3", "5"):
                    for strategy in (
                        "method_topk",
                        "random_k",
                        "oracle_first_anomalous",
                    ):
                        for measure in ("comprehensiveness", "sufficiency"):
                            key = (
                                f"faithfulness|{method}|{k}|{strategy}|{measure}"
                            )
                            if key not in summaries:
                                continue
                            stats = metric_stats(summaries[key])
                            faithfulness.append({
                                "split": "test",
                                "population": "all_positive_reference_seed42",
                                "seed": 42,
                                "variant": variant,
                                "scope": scope,
                                "method": method,
                                "k": int(k),
                                "strategy": strategy,
                                "measure": measure,
                                **stats,
                            })
    return pd.DataFrame(localization), pd.DataFrame(faithfulness)


def loo_empty_rows(metrics):
    rows = []
    for split in SPLIT_NAMES:
        for variant in VARIANTS:
            node = metrics["results"][split]["mixed_primary"][variant]["all_windows"]
            summaries = node["metric_summaries"]
            for method in ("LOO", "LOO_EMPTY"):
                for metric_name in ("HR@1", "HR@3", "HR@5", "MRR"):
                    for mode in (
                        "earlier_position",
                        "analytic_random",
                        "improvement_over_random",
                    ):
                        key = f"localization|{method}|{mode}|{metric_name}"
                        if key not in summaries:
                            continue
                        stats = metric_stats(summaries[key])
                        rows.append({
                            "split": split,
                            "population": "mixed_primary",
                            "seed": "42 only",
                            "variant": variant,
                            "scope": "all_windows",
                            "method": method,
                            "measure": mode,
                            "metric": metric_name,
                            **stats,
                        })
    return pd.DataFrame(rows)


def paired_rows(metrics):
    rows = []
    mixed = metrics["paired_ID_minus_TOK"]
    for split in SPLIT_NAMES:
        pop_node = mixed[split].get("mixed_primary", {})
        for scope in ("all_windows", "no_empty", "detected"):
            node = pop_node.get(scope, {})
            for key, value in node.get("metric_differences", {}).items():
                if (
                    key in {
                        "localization|ATT|improvement_over_random|HR@1",
                        "localization|ATT|improvement_over_random|HR@3",
                        "localization|ATT|improvement_over_random|MRR",
                        "localization|LOO|improvement_over_random|HR@1",
                        "localization|LOO|improvement_over_random|HR@3",
                        "localization|LOO|improvement_over_random|MRR",
                        "faithfulness|ATT|3|method_topk|comprehensiveness",
                        "faithfulness|LOO|3|method_topk|comprehensiveness",
                    }
                ):
                    ci = value.get("ci95", {})
                    rows.append({
                        "scope": scope,
                        "split": split,
                        "stratum": "ALL",
                        "metric": key,
                        "difference_mean_ID_minus_TOK": value.get(
                            "difference_mean_ID_minus_TOK"
                        ),
                        "ci95_low": ci.get("ci95_low"),
                        "ci95_high": ci.get("ci95_high"),
                        "window_count": value.get("window_count"),
                        "positive_count": value.get("positive_count"),
                        "status": "too few positives" if value.get("status") else "",
                    })
    strata_node = mixed.get("test", {}).get("strata", {})
    for stratum in STRATA:
        for scope in ("all_windows", "no_empty"):
            node = strata_node.get(stratum, {}).get(scope, {})
            if node.get("status") == "too few positives":
                rows.append({
                    "scope": scope,
                    "split": "test",
                    "stratum": stratum,
                    "metric": "paired_requested_metrics",
                    "difference_mean_ID_minus_TOK": None,
                    "ci95_low": None,
                    "ci95_high": None,
                    "window_count": node.get("window_count"),
                    "positive_count": node.get("positive_count"),
                    "status": "too few positives",
                })
                continue
            for key, value in node.get("metric_differences", {}).items():
                if (
                    key in {
                        "localization|ATT|improvement_over_random|HR@1",
                        "localization|ATT|improvement_over_random|HR@3",
                        "localization|ATT|improvement_over_random|MRR",
                        "localization|LOO|improvement_over_random|HR@1",
                        "localization|LOO|improvement_over_random|HR@3",
                        "localization|LOO|improvement_over_random|MRR",
                        "faithfulness|ATT|3|method_topk|comprehensiveness",
                        "faithfulness|LOO|3|method_topk|comprehensiveness",
                    }
                ):
                    ci = value.get("ci95", {})
                    rows.append({
                        "scope": scope,
                        "split": "test",
                        "stratum": stratum,
                        "metric": key,
                        "difference_mean_ID_minus_TOK": value.get(
                            "difference_mean_ID_minus_TOK"
                        ),
                        "ci95_low": ci.get("ci95_low"),
                        "ci95_high": ci.get("ci95_high"),
                        "window_count": value.get("window_count"),
                        "positive_count": value.get("positive_count"),
                        "status": "",
                    })
    return pd.DataFrame(rows)


def stratum_counts():
    windows = pd.read_parquet(
        WINDOWS / "test_windows.parquet",
        engine="pyarrow",
    ).sort_values("window_index", kind="mergesort")
    ids = pd.read_parquet(
        PARSED / "test_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    mixed_ids = set(pd.read_parquet(
        WINDOWS / "mixed_window_ids_test.parquet",
        engine="pyarrow",
    )["window_id"].astype(str))
    counts = {stratum: [] for stratum in STRATA}
    stratum_by_window = {}
    for row in windows.itertuples(index=False):
        if str(row.window_id) not in mixed_ids:
            continue
        unseen = [
            int(ids.loc[chrono_idx] == -1)
            for chrono_idx in range(
                int(row.start_chrono_idx),
                int(row.end_chrono_idx) + 1,
            )
        ]
        fraction = sum(unseen) / len(unseen)
        stratum = "A" if fraction == 0 else ("B" if fraction <= 0.5 else "C")
        stratum_by_window[str(row.window_id)] = stratum
        if int(row.window_label) == 1:
            counts[stratum].append(str(row.window_id))
    return stratum_by_window, counts


def unseen_diagnostics():
    _, mixed_counts = stratum_counts()
    stratum_by_window, _ = stratum_counts()
    templates = pd.read_parquet(
        PARSED / "test_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    windows = pd.read_parquet(
        WINDOWS / "test_windows.parquet",
        engine="pyarrow",
    ).set_index("window_id")
    unit_rows_by_variant = {}
    for variant in VARIANTS:
        seed_rows = []
        for seed in SEEDS:
            for row in unit_rows(variant, seed, "test", mixed_only=True):
                seed_rows.append((seed, row))
        unit_rows_by_variant[variant] = seed_rows

    seen_unseen_rows = []
    for variant in VARIANTS:
        for group_name in ("all_anomalous_seen", "at_least_one_unseen"):
            per_seed = []
            counts = []
            for seed in SEEDS:
                values1 = []
                values3 = []
                for row_seed, row in unit_rows_by_variant[variant]:
                    if row_seed != seed:
                        continue
                    window = windows.loc[row["window_id"]]
                    mask = np.asarray(window["line_anomaly_mask"], dtype=bool)
                    if not mask.any():
                        continue
                    chrono = range(
                        int(window["start_chrono_idx"]),
                        int(window["end_chrono_idx"]) + 1,
                    )
                    template_values = [
                        int(templates.loc[idx])
                        for idx in chrono
                    ]
                    anomalous_template_values = [
                        template_values[pos]
                        for pos, flagged in enumerate(mask)
                        if flagged
                    ]
                    if group_name == "all_anomalous_seen":
                        include = bool(anomalous_template_values) and all(
                            value >= 0 for value in anomalous_template_values
                        )
                    else:
                        include = any(
                            value == -1 for value in anomalous_template_values
                        )
                    if include:
                        values1.append(
                            row["localization"][variant if variant in row["localization"] else "ATT"]["earlier_position"]["HR@1"]
                            if False else row["localization"]["ATT"]["earlier_position"]["HR@1"]
                        )
                        values3.append(
                            row["localization"]["ATT"]["earlier_position"]["HR@3"]
                        )
                values1 = []
                values3 = []
                for row_seed, row in unit_rows_by_variant[variant]:
                    if row_seed != seed:
                        continue
                    window = windows.loc[row["window_id"]]
                    mask = np.asarray(window["line_anomaly_mask"], dtype=bool)
                    chrono = list(range(
                        int(window["start_chrono_idx"]),
                        int(window["end_chrono_idx"]) + 1,
                    ))
                    template_values = [
                        int(templates.loc[idx]) for idx in chrono
                    ]
                    anomalous_template_values = [
                        template_values[pos]
                        for pos, flagged in enumerate(mask)
                        if flagged
                    ]
                    if group_name == "all_anomalous_seen":
                        include = bool(anomalous_template_values) and all(
                            value >= 0 for value in anomalous_template_values
                        )
                    else:
                        include = any(value == -1 for value in anomalous_template_values)
                    if include:
                        values1.append(
                            row["localization"]["ATT"]["earlier_position"]["HR@1"]
                        )
                        values3.append(
                            row["localization"]["ATT"]["earlier_position"]["HR@3"]
                        )
                for method in ("ATT", "LOO"):
                    # ATT and LOO are filled below in a separate per-method loop.
                    pass
                per_seed.append((values1, values3))
                counts.append(len(values1))
            for method in ("ATT", "LOO"):
                method_hr1 = []
                method_hr3 = []
                counts = []
                for seed in SEEDS:
                    values1 = []
                    values3 = []
                    for row_seed, row in unit_rows_by_variant[variant]:
                        if row_seed != seed:
                            continue
                        window = windows.loc[row["window_id"]]
                        mask = np.asarray(window["line_anomaly_mask"], dtype=bool)
                        chrono = list(range(
                            int(window["start_chrono_idx"]),
                            int(window["end_chrono_idx"]) + 1,
                        ))
                        template_values = [int(templates.loc[idx]) for idx in chrono]
                        anomalous_template_values = [
                            template_values[pos]
                            for pos, flagged in enumerate(mask)
                            if flagged
                        ]
                        if group_name == "all_anomalous_seen":
                            include = bool(anomalous_template_values) and all(
                                value >= 0 for value in anomalous_template_values
                            )
                        else:
                            include = any(value == -1 for value in anomalous_template_values)
                        if include:
                            values1.append(
                                row["localization"][method]["earlier_position"]["HR@1"]
                            )
                            values3.append(
                                row["localization"][method]["earlier_position"]["HR@3"]
                            )
                    counts.append(len(values1))
                    method_hr1.append(finite_mean(values1))
                    method_hr3.append(finite_mean(values3))
                if all(count >= 30 for count in counts):
                    hr1_stats = {
                        "mean_across_seeds": finite_mean(method_hr1),
                        "sd_across_seeds": (
                            float(np.std(method_hr1, ddof=1))
                            if len(method_hr1) > 1 else None
                        ),
                    }
                    hr3_stats = {
                        "mean_across_seeds": finite_mean(method_hr3),
                        "sd_across_seeds": (
                            float(np.std(method_hr3, ddof=1))
                            if len(method_hr3) > 1 else None
                        ),
                    }
                    status = ""
                else:
                    hr1_stats = {"mean_across_seeds": None, "sd_across_seeds": None}
                    hr3_stats = {"mean_across_seeds": None, "sd_across_seeds": None}
                    status = "too few positives"
                seen_unseen_rows.append({
                    "variant": variant,
                    "group": group_name,
                    "method": method,
                    "counts_per_seed": json.dumps(dict(zip(SEEDS, counts))),
                    "mixed_positive_count_per_seed": counts,
                    "HR@1_mean": hr1_stats["mean_across_seeds"],
                    "HR@1_sd": hr1_stats["sd_across_seeds"],
                    "HR@3_mean": hr3_stats["mean_across_seeds"],
                    "HR@3_sd": hr3_stats["sd_across_seeds"],
                    "status": status,
                })
    return pd.DataFrame(seen_unseen_rows)


def top_attended_unseen_by_stratum():
    windows = pd.read_parquet(
        WINDOWS / "test_windows.parquet",
        engine="pyarrow",
    ).set_index("window_id")
    templates = pd.read_parquet(
        PARSED / "test_templates.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "template_id"],
    ).set_index("chrono_idx")["template_id"]
    stratum_by_window, stratum_counts_map = stratum_counts()
    rows = []
    for variant in ("ID",):
        for seed in SEEDS:
            scores = pd.read_parquet(
                DATA / f"phase3c_scores_{variant}_seed{seed}_test.parquet",
                engine="pyarrow",
            )
            att = scores[scores["method"] == "ATT"]
            per_stratum = {stratum: [] for stratum in STRATA}
            for window_id, group in att.groupby("window_id", sort=False):
                stratum = stratum_by_window.get(str(window_id))
                if stratum is None:
                    continue
                top = group.sort_values(
                    ["score", "position"],
                    ascending=[False, True],
                    kind="mergesort",
                ).iloc[0]
                position = int(top["position"])
                window = windows.loc[str(window_id)]
                chrono_idx = int(window["start_chrono_idx"]) + position
                per_stratum[stratum].append(
                    int(templates.loc[chrono_idx] == -1)
                )
            for stratum in STRATA:
                values = per_stratum[stratum]
                rows.append({
                    "variant": variant,
                    "seed": seed,
                    "stratum": stratum,
                    "top1_count": len(values),
                    "unseen_top1_count": int(sum(values)),
                    "unseen_top1_share": float(np.mean(values)) if values else None,
                    "mixed_positive_count": len(stratum_counts_map[stratum]),
                    "status": (
                        ""
                        if len(stratum_counts_map[stratum]) >= 30
                        else "too few positives"
                    ),
                })
    return pd.DataFrame(rows)


def agreement_by_stratum(metrics):
    rows = []
    mixed = metrics["results"]["test"]["mixed_primary"]
    for variant in VARIANTS:
        for stratum in STRATA:
            node = mixed[variant]["strata"][stratum]["all_windows"]
            if node.get("status") == "too few positives":
                rows.append({
                    "variant": variant,
                    "stratum": stratum,
                    "mixed_positive_windows": node.get("positive_count"),
                    "Spearman_mean": None,
                    "Spearman_sd": None,
                    "Jaccard_mean": None,
                    "Jaccard_sd": None,
                    "status": "too few positives",
                })
                continue
            summaries = node["metric_summaries"]
            rho = metric_stats(summaries["agreement|spearman_rho"])
            jaccard = metric_stats(summaries["agreement|jaccard_top3"])
            rows.append({
                "variant": variant,
                "stratum": stratum,
                "mixed_positive_windows": node.get("positive_count_observations"),
                "Spearman_mean": rho["mean_across_seeds"],
                "Spearman_sd": rho["sd_across_seeds"],
                "Jaccard_mean": jaccard["mean_across_seeds"],
                "Jaccard_sd": jaccard["sd_across_seeds"],
                "status": "",
            })
    return pd.DataFrame(rows)


def top_examples():
    split = "test"
    variant = "TOK"
    seed = 42
    unit = load_unit(variant, seed, split)
    rows = [
        row for row in unit["window_results"]
        if row["is_mixed_primary"]
    ]
    ordered = sorted(
        rows,
        key=lambda row: (
            -row["localization"]["ATT"]["earlier_position"]["HR@1"],
            row["window_id"],
        ),
    )
    high = ordered[:5]
    low = sorted(
        rows,
        key=lambda row: (
            row["localization"]["ATT"]["earlier_position"]["HR@1"],
            row["window_id"],
        ),
    )[:5]

    scores = pd.read_parquet(
        DATA / f"phase3c_scores_{variant}_seed{seed}_{split}.parquet",
        engine="pyarrow",
    )
    att = scores[scores["method"] == "ATT"]
    windows = pd.read_parquet(
        WINDOWS / "test_windows.parquet",
        engine="pyarrow",
    ).set_index("window_id")
    raw = pd.read_parquet(
        SPLITS / "test_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content", "is_anomaly"],
    ).set_index("chrono_idx")

    examples = []
    for label, selected in (("highest", high), ("lowest", low)):
        for row in selected:
            window_id = row["window_id"]
            window = windows.loc[window_id]
            mask = np.asarray(window["line_anomaly_mask"], dtype=bool)
            group = att[att["window_id"] == window_id].sort_values(
                ["score", "position"],
                ascending=[False, True],
                kind="mergesort",
            )
            top_positions = [int(value) for value in group.head(3)["position"]]
            start = int(window["start_chrono_idx"])
            top_content = [
                repr(str(raw.loc[start + position, "content"]))
                for position in top_positions
            ]
            anomalous_positions = [
                position for position, flagged in enumerate(mask) if flagged
            ]
            anomalous_content = [
                repr(str(raw.loc[start + position, "content"]))
                for position in anomalous_positions
            ]
            examples.append({
                "group": label,
                "window_id": window_id,
                "ATT_HR@1": row["localization"]["ATT"]["earlier_position"]["HR@1"],
                "top3_positions": top_positions,
                "top3_content": top_content,
                "anomalous_positions": anomalous_positions,
                "anomalous_content": anomalous_content,
            })
    return pd.DataFrame(examples)


def markdown_table(df, columns=None):
    if columns is not None:
        df = df[columns]
    if df.empty:
        return "_NOT VERIFIED_\n"
    lines = ["| " + " | ".join(str(column) for column in df.columns) + " |",
             "| " + " | ".join("---" for _ in df.columns) + " |"]
    for values in df.itertuples(index=False, name=None):
        rendered = []
        for value in values:
            if value is None or (isinstance(value, float) and np.isnan(value)):
                rendered.append("")
            elif isinstance(value, (list, dict)):
                rendered.append(json.dumps(value, ensure_ascii=False))
            else:
                rendered.append(str(value))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines) + "\n"


def build_figure(metrics):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    x_labels = []
    att = []
    loo = []
    for split in ("val", "test"):
        for variant in VARIANTS:
            x_labels.append(f"{split.upper()} {variant}")
            node = metrics["results"][split]["mixed_primary"][variant]["all_windows"]
            att.append(node["metric_summaries"][f"localization|ATT|improvement_over_random|HR@1"]["mean_across_seeds"])
            loo.append(node["metric_summaries"][f"localization|LOO|improvement_over_random|HR@1"]["mean_across_seeds"])
    att3 = []
    loo3 = []
    for split in ("val", "test"):
        for variant in VARIANTS:
            node = metrics["results"][split]["mixed_primary"][variant]["all_windows"]
            att3.append(node["metric_summaries"][f"localization|ATT|improvement_over_random|HR@3"]["mean_across_seeds"])
            loo3.append(node["metric_summaries"][f"localization|LOO|improvement_over_random|HR@3"]["mean_across_seeds"])

    x = np.arange(len(x_labels))
    width = 0.36
    for ax, metric_name, att_values, loo_values in (
        (axes[0], "HR@1", att, loo),
        (axes[1], "HR@3", att3, loo3),
    ):
        ax.bar(x - width / 2, att_values, width, label="ATT", color="#4C78A8")
        ax.bar(x + width / 2, loo_values, width, label="LOO", color="#F58518")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=25, ha="right")
        ax.set_title(f"Improvement over analytic random: {metric_name}")
        ax.set_ylabel("Seed-averaged difference")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path = FIGURES / "phase3c_report_figure.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    metrics = load_metrics()
    loc = localization_rows(metrics)
    faith = faithfulness_rows(metrics)
    strata_loc, strata_faith = strata_rows(metrics)
    paired = paired_rows(metrics)
    reference_loc, reference_faith = reference_rows(metrics)
    loo_empty = loo_empty_rows(metrics)
    unseen = unseen_diagnostics()
    attended_unseen = top_attended_unseen_by_stratum()
    agreement = agreement_by_stratum(metrics)
    examples = top_examples()

    loc.to_csv(DATA / "phase3c_report_localization.csv", index=False)
    faith.to_csv(DATA / "phase3c_report_faithfulness.csv", index=False)
    strata_loc.to_csv(DATA / "phase3c_report_strata_localization.csv", index=False)
    strata_faith.to_csv(DATA / "phase3c_report_strata_faithfulness.csv", index=False)
    paired.to_csv(DATA / "phase3c_report_paired.csv", index=False)
    reference_loc.to_csv(DATA / "phase3c_report_reference_localization.csv", index=False)
    reference_faith.to_csv(DATA / "phase3c_report_reference_faithfulness.csv", index=False)
    loo_empty.to_csv(DATA / "phase3c_report_loo_empty.csv", index=False)
    unseen.to_csv(DATA / "phase3c_report_seen_unseen.csv", index=False)
    attended_unseen.to_csv(DATA / "phase3c_report_attended_unseen.csv", index=False)
    agreement.to_csv(DATA / "phase3c_report_agreement_strata.csv", index=False)
    examples.to_csv(DATA / "phase3c_report_top_examples.csv", index=False)
    examples.to_json(
        DATA / "phase3c_report_top_examples.json",
        orient="records",
        force_ascii=False,
        indent=2,
    )

    source_path = ROOT / "src" / "phase3c_run.py"
    source = source_path.read_text(encoding="utf-8")
    source_lines = source.splitlines()

    def exact_lines(start, end):
        return "\n".join(
            f"L{line_number}: {source_lines[line_number - 1]}"
            for line_number in range(start, end + 1)
        )

    definition_lines = {
        "improvement_over_random": {
            "code": exact_lines(478, 481),
            "formula": "method HR - analytic random HR",
            "signed": "higher is better",
        },
        "comprehensiveness": {
            "code": "\n".join([
                exact_lines(387, 388),
                exact_lines(405, 407),
            ]),
            "formula": "full_logit - deleted_logit",
            "signed": "higher = more faithful",
        },
        "sufficiency": {
            "code": "\n".join([
                exact_lines(388, 389),
                exact_lines(404, 408),
            ]),
            "formula": "full_logit - sufficient_logit",
            "signed": "lower = more faithful",
        },
    }
    (DATA / "phase3c_report_definitions.json").write_text(
        json.dumps(definition_lines, indent=2) + "\n",
        encoding="utf-8",
    )

    stratum_by_window, stratum_counts_map = stratum_counts()
    stratum_counts_per_seed = {}
    for variant in VARIANTS:
        stratum_counts_per_seed[variant] = {}
        for seed in SEEDS:
            for stratum in STRATA:
                count = sum(
                    1
                    for row in unit_rows(variant, seed, "test", mixed_only=True)
                    if row["stratum"] == stratum
                )
                stratum_counts_per_seed[variant].setdefault(stratum, {})[seed] = count

    figure_path = build_figure(metrics)

    md = []
    md.append("# Phase 3c Reporting Tables\n")
    md.append("## Definitions\n")
    md.append("`improvement_over_random = earlier-position method HR - analytic random HR`.\n")
    md.append(
        "Comprehensiveness = `full_logit - deleted_logit` (higher = more faithful). "
        "Sufficiency = `full_logit - sufficient_logit` (lower = more faithful).\n"
    )
    md.append("## VAL / TEST Localization\n")
    md.append(markdown_table(
        loc[
            [
                "split", "variant", "scope", "method", "measure", "metric",
                "mean_across_seeds", "sd_across_seeds", "ci95_low", "ci95_high",
                "window_count", "positive_count",
            ]
        ].head(192),
    ))
    md.append("## VAL / TEST Faithfulness\n")
    md.append(markdown_table(
        faith[
            [
                "split", "variant", "scope", "method", "k", "strategy",
                "measure", "mean_across_seeds", "sd_across_seeds",
                "ci95_low", "ci95_high", "window_count", "positive_count",
            ]
        ].head(216),
    ))
    md.append("## TEST Strata Counts Per Seed\n")
    counts_rows = []
    for variant in VARIANTS:
        for stratum in STRATA:
            counts_rows.append({
                "variant": variant,
                "stratum": stratum,
                **stratum_counts_per_seed[variant][stratum],
            })
    md.append(markdown_table(pd.DataFrame(counts_rows)))
    md.append("## Paired ID Minus TOK\n")
    md.append(markdown_table(paired.head(180)))
    md.append("## All-Positive Reference Seed 42\n")
    md.append(markdown_table(reference_loc.head(120)))
    md.append(markdown_table(reference_faith.head(216)))
    md.append("## LOO-EMPTY vs LOO Seed 42\n")
    md.append(markdown_table(loo_empty.head(96)))
    md.append("## Exploratory Seen / Unseen Anomalous Templates\n")
    md.append(markdown_table(unseen))
    md.append("## ID Top-1 ATT Unseen Share by Stratum\n")
    md.append(markdown_table(attended_unseen))
    md.append("## ATT vs LOO Agreement by Stratum\n")
    md.append(markdown_table(agreement))
    md.append("## TOK Seed-42 Test Top/Low ATT HR@1 Examples\n")
    md.append(markdown_table(examples))
    md.append("## Figure\n")
    md.append(
        "Existing phase3c_metrics.png uses two dense panels and crowded labels. "
        "The new figure separates HR@1 and HR@3, uses ID/TOK x val/test categories, "
        "and adds a clear zero line and legend.\n"
    )
    md.append(f"New figure: {figure_path.as_posix()}\n")

    report_path = DATA / "phase3c_report_tables.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    return {
        "report": str(report_path),
        "figure": str(figure_path),
        "localization_rows": len(loc),
        "faithfulness_rows": len(faith),
        "strata_localization_rows": len(strata_loc),
        "strata_faithfulness_rows": len(strata_faith),
        "paired_rows": len(paired),
        "reference_localization_rows": len(reference_loc),
        "reference_faithfulness_rows": len(reference_faith),
        "loo_empty_rows": len(loo_empty),
        "seen_unseen_rows": len(unseen),
        "attended_unseen_rows": len(attended_unseen),
        "agreement_rows": len(agreement),
        "top_example_rows": len(examples),
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
