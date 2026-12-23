import json
import time
from pathlib import Path

import pandas as pd
import jsonpickle

from src.config import (
    SPLITS_DIR,
    PARSED_DIR,
    PHASE2_METADATA,
    METADATA_FILE,
    RANDOM_SEED,
)
from src.parser_drain import (
    build_miner,
    train_miner,
    parse_frozen_split,
    save_templates,
)
from src.utr import run_utr


def main():
    print("===== PHASE 2: FROZEN DRAIN3 PARSING =====")
    phase1 = json.load(open(METADATA_FILE, "r", encoding="utf-8"))
    train_range = (
        int(phase1["split_verification"]["split_stats"]["train"]["timestamp_min"]),
        int(phase1["split_verification"]["split_stats"]["train"]["timestamp_max"]),
    )

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    frames = {}
    for split_name in ("train", "val", "test"):
        print(f"Loading {split_name} split...")
        frame = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "content", "is_anomaly", "label"],
        ).sort_values(["chrono_idx"], kind="mergesort")
        frames[split_name] = frame

    print("Fitting Drain3 on TRAIN only...")
    started = time.time()
    miner = build_miner()
    train_ids, train_counts, train_anom_counts, empty_seen = train_miner(
        miner, frames["train"]
    )
    n_clusters = len(miner.drain.clusters)
    elapsed_fit = time.time() - started
    print(f"TRAIN fitting complete: {n_clusters:,} templates in {elapsed_fit:.2f}s")

    if len(frames["train"]) == 0:
        raise AssertionError("TRAIN split is empty")
    train_min_idx = int(frames["train"]["chrono_idx"].min())
    train_max_idx = int(frames["train"]["chrono_idx"].max())
    assert train_min_idx >= 0
    assert train_max_idx < int(frames["val"]["chrono_idx"].min())

    templates = save_templates(miner, train_counts, train_anom_counts, PARSED_DIR)
    state_file = PARSED_DIR / "drain3_state.bin"
    state_file.write_text(
        jsonpickle.dumps(miner.drain, keys=True),
        encoding="utf-8",
    )

    cache = {}
    template_outputs = {}
    for split_name in ("train", "val", "test"):
        print(f"Frozen parsing {split_name}...")
        if split_name == "train":
            ids = train_ids
            matched_count = sum(
                template_id >= 0 for template_id in ids.values()
            )
            unmatched_count = sum(
                template_id == -1 for template_id in ids.values()
            )
        else:
            ids, matched_count, unmatched_count = parse_frozen_split(
                miner,
                split_name,
                frames[split_name],
                empty_seen,
                cache,
            )

        template_outputs[split_name] = ids
        out = pd.DataFrame(
            [
                {"chrono_idx": chrono_idx, "template_id": template_id}
                for chrono_idx, template_id in ids.items()
            ]
        )
        out.to_parquet(
            PARSED_DIR / f"{split_name}_templates.parquet",
            index=False,
            engine="pyarrow",
        )
        assert len(miner.drain.clusters) == n_clusters
        print(
            f"{split_name}: matched={matched_count:,}, "
            f"unmatched={unmatched_count:,}"
        )

    rematch_count = sum(template_id >= 0 for template_id in template_outputs["train"].values())
    rematch_rate = rematch_count / len(frames["train"])

    print("Computing UTR descriptive statistics...")
    utr_report = run_utr(
        miner=miner,
        frames=frames,
        templates=templates,
        empty_seen=empty_seen,
        n_templates=n_clusters,
        rematch_rate=rematch_rate,
        elapsed_fit=elapsed_fit,
        train_template_ids=template_outputs["train"],
        val_template_ids=template_outputs["val"],
        test_template_ids=template_outputs["test"],
    )

    print("Saved Phase 2 metadata and figure.")


if __name__ == "__main__":
    main()
