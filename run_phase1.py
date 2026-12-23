import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.loader import load_bgl
from src.splitter import chronological_split
from src.windower import build_windows
from src.eda import save_eda_figure


def write_split_parquet(splits):
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split_columns = [
        "raw_line_id", "label", "timestamp", "date", "node",
        "timestamp_text", "node_repeat", "log_type", "component",
        "level", "content", "is_anomaly", "chrono_idx",
    ]
    for split_name, frame in splits.items():
        frame.to_parquet(
            config.SPLITS_DIR / f"{split_name}_raw.parquet",
            index=False,
            engine="pyarrow",
        )


def write_window_parquet(window_frames):
    config.WINDOWS_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, frame in window_frames.items():
        frame.to_parquet(
            config.WINDOWS_DIR / f"{split_name}_windows.parquet",
            index=False,
            engine="pyarrow",
        )


def main():
    np.random.seed(config.RANDOM_SEED)
    print("Phase 1: loading and parsing BGL...")
    df, inspection = load_bgl(config.BGL_LOG)

    print("Chronological split 70/10/20...")
    splits, split_verification = chronological_split(df)

    print("Building non-overlapping 100-message windows...")
    window_frames, window_statistics = build_windows(splits)

    print("Saving split and window parquet files...")
    write_split_parquet(splits)
    write_window_parquet(window_frames)

    print("Generating 4-panel EDA figure...")
    save_eda_figure(df, splits, window_frames)

    metadata = {
        "parser_fitted": False,
        "model_trained": False,
        "random_seed": config.RANDOM_SEED,
        "window_size": config.WINDOW_SIZE,
        "ratios": {
            "train": config.TRAIN_RATIO,
            "val": config.VAL_RATIO,
            "test": config.TEST_RATIO,
        },
        "inspection_report": inspection,
        "split_verification": split_verification,
        "window_statistics": window_statistics,
        "boundary_timestamp_tie_train_val": split_verification["boundary_timestamp_ties"]["train_val"]["real_tie_exists"],
        "boundary_timestamp_tie_val_test": split_verification["boundary_timestamp_ties"]["val_test"]["real_tie_exists"],
    }
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METADATA_FILE, "w", encoding="utf-8") as destination:
        json.dump(metadata, destination, indent=2, ensure_ascii=False)

    print(f"Saved metadata: {config.METADATA_FILE}")
    print(f"Saved EDA figure: {config.EDA_FIGURE}")
    print("Phase 1 complete.")


if __name__ == "__main__":
    main()
