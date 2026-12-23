import json

import pandas as pd

from .config import WINDOWS_DIR, PROCESSED_DIR, NEURAL_SEEDS


def estimate_runtime():
    split_counts = {}
    mixed_counts = {}
    positive_counts = {}
    for split_name in ("val", "test"):
        windows = pd.read_parquet(
            WINDOWS_DIR / f"{split_name}_windows.parquet",
            engine="pyarrow",
            columns=["window_id", "window_label"],
        )
        positive_counts[split_name] = int(windows["window_label"].sum())
        mixed = pd.read_parquet(
            WINDOWS_DIR / f"mixed_window_ids_{split_name}.parquet",
            engine="pyarrow",
            columns=["window_id"],
        )
        mixed_counts[split_name] = len(mixed)

    first_epoch = {"ID": 62.11, "TOK": 217.20}
    train_window_capacity = 33236
    deletion_windows = (
        100
        * len(NEURAL_SEEDS)
        * sum(
            2 * (mixed_counts[split_name] + positive_counts[split_name])
            for split_name in ("val", "test")
        )
    )
    variant_estimates = {}
    for variant in ("ID", "TOK"):
        throughput = train_window_capacity / first_epoch[variant]
        seconds = deletion_windows / throughput
        variant_estimates[variant] = {
            "estimated_seconds": seconds,
            "estimated_minutes": seconds / 60,
        }
    total_seconds = sum(item["estimated_seconds"] for item in variant_estimates.values())
    return {
        "mixed_counts": mixed_counts,
        "positive_counts": positive_counts,
        "loo_deletion_forward_calls": deletion_windows,
        "variant_estimates": variant_estimates,
        "total_estimated_seconds": total_seconds,
        "total_estimated_minutes": total_seconds / 60,
        "limit_minutes": 90,
        "stop": total_seconds > 90 * 60,
    }


def main():
    estimate = estimate_runtime()
    print(json.dumps(estimate, indent=2))
    if estimate["stop"]:
        print(
            "STOP: estimated total LOO compute exceeds 90 minutes "
            f"({estimate['total_estimated_minutes']:.2f} minutes)."
        )
    output = PROCESSED_DIR / "phase3c_runtime_guard.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(estimate, destination, indent=2)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
