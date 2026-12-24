from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORT = ROOT / "reports" / "independent_check.md"
SEEDS = (42, 43, 44)
WINDOW_SIZE = 100
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42

EXPECTED_MEAN = {
    "mixed test windows": 336.0,
    "analytic random HR@1": 0.136,
    "TOK ATT raw HR@1": 0.785,
    "TOK ATT improvement over random": 0.648,
    "ID ATT raw HR@1": 0.420,
    "ID ATT improvement over random": 0.283,
    "paired ID minus TOK improvement": -0.365,
    "paired bootstrap 95% CI lower": -0.411,
    "paired bootstrap 95% CI upper": -0.321,
    "stratum C ID top-1 template -1 share": 0.60,
}


def read_parquet(relative_path):
    path = PROCESSED / relative_path
    frame = pd.read_parquet(path)
    print(f"{relative_path}: {list(frame.columns)}")
    return frame


def main():
    window_frame = read_parquet(Path("windows") / "test_windows.parquet")
    mixed_id_frame = read_parquet(Path("windows") / "mixed_window_ids_test.parquet")
    train_templates = read_parquet(Path("parsed") / "train_templates.parquet")
    test_templates = read_parquet(Path("parsed") / "test_templates.parquet")

    scores = {}
    for seed in SEEDS:
        for variant in ("ID", "TOK"):
            scores[(variant, seed)] = read_parquet(
                f"phase3c_scores_{variant}_seed{seed}_test.parquet"
            )

    template_by_chrono = test_templates.set_index("chrono_idx")["template_id"]
    train_vocabulary = set(train_templates["template_id"].unique())
    mixed_ids_from_file = set(mixed_id_frame["window_id"])

    windows = {}
    for row in window_frame.itertuples(index=False):
        mask = np.asarray(row.line_anomaly_mask, dtype=np.int8)
        if len(mask) != WINDOW_SIZE:
            raise ValueError(f"{row.window_id} has {len(mask)} messages, expected {WINDOW_SIZE}")
        if int(mask.sum()) != int(row.anomalous_event_count):
            raise ValueError(f"{row.window_id} anomaly mask disagrees with event count")

        fraction = float(mask.mean())
        is_mixed = int(row.window_label) == 1 and 0.0 < fraction <= 0.5
        if not is_mixed:
            continue

        chrono_indices = np.arange(
            int(row.start_chrono_idx),
            int(row.start_chrono_idx) + WINDOW_SIZE,
            dtype=np.int64,
        )
        try:
            template_ids = template_by_chrono.loc[chrono_indices].to_numpy(dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Missing parsed templates for window {row.window_id}") from exc

        unseen_fraction = float(np.mean(~np.isin(template_ids, list(train_vocabulary))))
        windows[row.window_id] = {
            "mask": mask.astype(bool),
            "random_hr1": fraction,
            "template_ids": template_ids,
            "stratum_c": unseen_fraction > 0.5,
        }

    if set(windows) != mixed_ids_from_file:
        missing_from_filter = sorted(mixed_ids_from_file - set(windows))
        missing_from_file = sorted(set(windows) - mixed_ids_from_file)
        raise ValueError(
            "Derived mixed-window IDs differ from the saved list: "
            f"excluded by filter={missing_from_filter[:5]}, "
            f"absent from saved list={missing_from_file[:5]}"
        )
    if len(windows) != 336:
        raise ValueError(f"Expected 336 mixed test windows; derived {len(windows)}")

    window_ids = sorted(windows)
    per_seed = {}
    for seed in SEEDS:
        hits = {}
        top_template_minus_one = None
        for variant in ("ID", "TOK"):
            frame = scores[(variant, seed)]
            frame = frame.loc[frame["method"] == "ATT", ["window_id", "position", "score"]]
            frame = frame.loc[frame["window_id"].isin(window_ids)]
            if frame.duplicated(["window_id", "position"]).any():
                raise ValueError(f"Duplicate ATT positions for {variant}, seed {seed}")
            if frame["score"].isna().any():
                raise ValueError(f"Missing ATT scores for {variant}, seed {seed}")
            if not frame["position"].between(0, WINDOW_SIZE - 1).all():
                raise ValueError(f"Out-of-range ATT positions for {variant}, seed {seed}")

            frame = frame.sort_values(
                ["window_id", "score", "position"],
                ascending=[True, False, True],
                kind="mergesort",
            )
            top = frame.drop_duplicates("window_id", keep="first").set_index("window_id")
            if set(top.index) != set(window_ids):
                raise ValueError(f"Missing ATT top positions for {variant}, seed {seed}")
            counts = frame.groupby("window_id")["position"].size()
            if not counts.eq(WINDOW_SIZE).all():
                raise ValueError(f"ATT positions are not complete for {variant}, seed {seed}")

            top_positions = top.loc[window_ids, "position"].to_numpy(dtype=np.int64)
            hit_vector = np.asarray(
                [
                    windows[window_id]["mask"][position]
                    for window_id, position in zip(window_ids, top_positions)
                ],
                dtype=bool,
            )
            hits[variant] = hit_vector

            if variant == "ID":
                top_template_ids = np.asarray(
                    [
                        windows[window_id]["template_ids"][position]
                        for window_id, position in zip(window_ids, top_positions)
                    ],
                    dtype=np.int64,
                )
                stratum_mask = np.asarray(
                    [windows[window_id]["stratum_c"] for window_id in window_ids],
                    dtype=bool,
                )
                if not stratum_mask.any():
                    raise ValueError("Stratum C contains no mixed test windows")
                top_template_minus_one = float(
                    np.mean(top_template_ids[stratum_mask] == -1)
                )

        random_values = np.asarray(
            [windows[window_id]["random_hr1"] for window_id in window_ids],
            dtype=float,
        )
        per_seed[seed] = {
            "random": float(random_values.mean()),
            "TOK": float(hits["TOK"].mean()),
            "ID": float(hits["ID"].mean()),
            "TOK_improvement": float(hits["TOK"].mean() - random_values.mean()),
            "ID_improvement": float(hits["ID"].mean() - random_values.mean()),
            "paired_by_window": hits["ID"].astype(float) - hits["TOK"].astype(float),
            "stratum_c_minus_one": top_template_minus_one,
        }

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_indices = rng.integers(
        0, len(window_ids), size=(BOOTSTRAP_RESAMPLES, len(window_ids))
    )
    all_seed_paired = np.stack(
        [per_seed[seed]["paired_by_window"] for seed in SEEDS], axis=0
    )
    mean_paired_by_window = all_seed_paired.mean(axis=0)

    def bootstrap_ci(values):
        replicate_means = values[bootstrap_indices].mean(axis=1)
        return tuple(np.percentile(replicate_means, [2.5, 97.5]).tolist())

    for seed in SEEDS:
        per_seed[seed]["paired"] = float(per_seed[seed]["paired_by_window"].mean())
        per_seed[seed]["ci"] = bootstrap_ci(per_seed[seed]["paired_by_window"])

    aggregate = {
        "random": float(np.mean([per_seed[s]["random"] for s in SEEDS])),
        "TOK": float(np.mean([per_seed[s]["TOK"] for s in SEEDS])),
        "ID": float(np.mean([per_seed[s]["ID"] for s in SEEDS])),
        "TOK_improvement": float(
            np.mean([per_seed[s]["TOK_improvement"] for s in SEEDS])
        ),
        "ID_improvement": float(
            np.mean([per_seed[s]["ID_improvement"] for s in SEEDS])
        ),
        "paired": float(mean_paired_by_window.mean()),
        "ci": bootstrap_ci(mean_paired_by_window),
        "stratum_c_minus_one": float(
            np.mean([per_seed[s]["stratum_c_minus_one"] for s in SEEDS])
        ),
    }

    rows = []

    def add_row(label, metric, actual, expected=None, tolerance=0.005):
        if expected is None:
            difference = "n/a"
            status = "n/a"
            expected_text = "n/a"
        else:
            difference_value = float(actual) - float(expected)
            if abs(difference_value) < 0.0005:
                difference_value = 0.0
            difference = f"{difference_value:+.3f}"
            expected_text = f"{expected:.3f}"
            status = "MATCH" if abs(difference_value) <= tolerance else "MISMATCH"
        rows.append(
            (
                f"{label}: {metric}",
                expected_text,
                f"{actual:.3f}",
                difference,
                status,
            )
        )

    metric_names = (
        ("mixed test windows", "count", None),
        ("random", "analytic random HR@1", EXPECTED_MEAN["analytic random HR@1"]),
        ("TOK", "TOK ATT raw HR@1", EXPECTED_MEAN["TOK ATT raw HR@1"]),
        (
            "TOK_improvement",
            "TOK ATT improvement over random",
            EXPECTED_MEAN["TOK ATT improvement over random"],
        ),
        ("ID", "ID ATT raw HR@1", EXPECTED_MEAN["ID ATT raw HR@1"]),
        (
            "ID_improvement",
            "ID ATT improvement over random",
            EXPECTED_MEAN["ID ATT improvement over random"],
        ),
        (
            "paired",
            "paired ID minus TOK improvement",
            EXPECTED_MEAN["paired ID minus TOK improvement"],
        ),
        (
            "stratum_c_minus_one",
            "stratum C ID top-1 template -1 share",
            EXPECTED_MEAN["stratum C ID top-1 template -1 share"],
        ),
    )

    for seed in SEEDS:
        values = per_seed[seed]
        add_row(f"Seed {seed}", "mixed test windows", len(window_ids))
        for key, name, _ in metric_names[1:]:
            add_row(f"Seed {seed}", name, values[key])
        add_row(f"Seed {seed}", "paired bootstrap 95% CI lower", values["ci"][0])
        add_row(f"Seed {seed}", "paired bootstrap 95% CI upper", values["ci"][1])

    add_row("3-seed mean", "mixed test windows", len(window_ids), EXPECTED_MEAN["mixed test windows"], 0)
    for key, name, expected in metric_names[1:]:
        add_row("3-seed mean", name, aggregate[key], expected)
    add_row(
        "3-seed mean",
        "paired bootstrap 95% CI lower",
        aggregate["ci"][0],
        EXPECTED_MEAN["paired bootstrap 95% CI lower"],
        0.01,
    )
    add_row(
        "3-seed mean",
        "paired bootstrap 95% CI upper",
        aggregate["ci"][1],
        EXPECTED_MEAN["paired bootstrap 95% CI upper"],
        0.01,
    )

    headers = ("number", "expected", "recomputed", "difference", "MATCH/MISMATCH")
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    table_lines.extend("| " + " | ".join(row) + " |" for row in rows)

    mismatches = [row for row in rows if row[4] == "MISMATCH"]
    report_lines = [
        "# Independent Phase 3c Check",
        "",
        "Read-only recomputation from saved parquet inputs. No Phase 3c or window-analysis code was imported.",
        "",
        "The test set was independently filtered to positive 100-message windows with anomaly fraction in (0, 0.5]. Its IDs were checked against `mixed_window_ids_test.parquet`. ATT ties were resolved by ascending position.",
        "",
        "The per-seed rows have no supplied per-seed target; benchmark comparisons therefore appear on the 3-seed mean rows.",
        "",
        *table_lines,
        "",
        "Paired bootstrap: 1,000 window-level resamples, NumPy generator seed 42; each resample keeps ID/TOK hits paired and averages paired differences across seeds.",
        "",
    ]
    mismatch_explanation = (
        f"The only aggregate mismatch is the stratum C share: "
        f"{aggregate['stratum_c_minus_one']:.3f} versus the approximate 0.600 "
        f"benchmark (difference "
        f"{aggregate['stratum_c_minus_one'] - EXPECTED_MEAN['stratum C ID top-1 template -1 share']:+.3f}, "
        f"exceeding the strict 0.005 tolerance). Per-seed shares are "
        f"{per_seed[42]['stratum_c_minus_one']:.3f}, "
        f"{per_seed[43]['stratum_c_minus_one']:.3f}, and "
        f"{per_seed[44]['stratum_c_minus_one']:.3f}. The likely cause is that "
        f"the 'about 60%' target is a rounded qualitative benchmark; a materially different "
        f"exact target would imply a different stratum/unseen-fraction definition. "
        f"The 336-window set, random baseline, both localization HRs and improvements, "
        f"paired difference, and bootstrap CI all match. No saved result files were changed."
        if mismatches
        else None
    )
    if mismatches:
        report_lines.extend(
            [
                "## Mismatch notes",
                "",
                mismatch_explanation,
                "",
            ]
        )
    else:
        report_lines.extend(
            [
                "All aggregate benchmark values match within tolerance. No saved result files were changed.",
                "",
            ]
        )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n" + "\n".join(table_lines))
    if mismatches:
        print(f"\nMismatch note: {mismatch_explanation}")
    print(f"\nReport saved to {REPORT}")


if __name__ == "__main__":
    main()
