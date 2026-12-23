import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from drain3.template_miner import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.masking import MaskingInstruction

from .config import (
    DRAIN_DEPTH,
    DRAIN_MAX_CHILDREN,
    DRAIN_MASKING_RULES,
    DRAIN_FULL_SEARCH_STRATEGY,
    SPLITS_DIR,
    WINDOWS_DIR,
    PARSED_DIR,
    METADATA_FILE,
    FIGURES_DIR,
)
from .parser_drain import build_miner, train_miner, parse_frozen_split


OUTPUT_JSON = SPLITS_DIR.parent / "phase2b_diagnostics.json"


def mask_content(content):
    masked = "" if content is None else str(content)
    for pattern, mask in DRAIN_MASKING_RULES:
        masked = re.sub(pattern, f"<{mask}>", masked)
    return masked


def masked_tokens(content):
    return set(mask_content(content).split())


def utc_date(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat()


def sensitivity_sets():
    split_frames = {}
    for split_name in ("train", "val", "test"):
        split_frames[split_name] = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "content", "is_anomaly", "component", "level"],
        ).sort_values(["chrono_idx"], kind="mergesort")

    sensitivity = {}
    unseen_sets = {}
    for threshold in (0.4, 0.5, 0.6):
        started = time.time()
        miner = build_miner(threshold)
        _, _, _, empty_seen = train_miner(miner, split_frames["train"])
        print(
            f"SENSITIVITY threshold={threshold}: "
            f"fit miner.drain.sim_th={miner.drain.sim_th}"
        )
        unseen_sets[str(threshold)] = {}
        result = {
            "threshold": threshold,
            "miner_drain_sim_th_at_fit": float(miner.drain.sim_th),
            "n_templates": len(miner.drain.clusters),
            "runtime_seconds": 0.0,
        }
        for split_name in ("val", "test"):
            ids, _, _ = parse_frozen_split(
                miner,
                split_name,
                split_frames[split_name],
                empty_seen,
                cache={},
            )
            print(
                f"  match time {split_name}: "
                f"miner.drain.sim_th={miner.drain.sim_th}"
            )
            unseen = {
                chrono_idx
                for chrono_idx, template_id in ids.items()
                if template_id == -1
            }
            unseen_sets[str(threshold)][split_name] = unseen
            result[split_name] = {
                "unseen_count": len(unseen),
                "utr_events": len(unseen) / len(split_frames[split_name]),
            }
        result["runtime_seconds"] = time.time() - started
        sensitivity[str(threshold)] = result

    symmetric_diffs = {}
    for left, right in (("0.4", "0.5"), ("0.5", "0.6")):
        symmetric_diffs[f"{left}_vs_{right}"] = {
            split_name: len(
                unseen_sets[left][split_name]
                ^ unseen_sets[right][split_name]
            )
            for split_name in ("val", "test")
        }

    return sensitivity, symmetric_diffs


def parser_independent_novelty():
    frames = {}
    train_vocab = set()
    train_full_strings = set()

    train = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    frames["train"] = train

    for row in train.itertuples(index=False):
        masked = mask_content(row.content)
        train_full_strings.add(masked)
        train_vocab.update(masked.split())

    for split_name in ("val", "test"):
        frames[split_name] = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "content", "is_anomaly", "component", "level"],
        ).sort_values(["chrono_idx"], kind="mergesort")

    def one_split(frame):
        unseen_token = []
        unseen_full = []
        unseen_fractions = []
        for row in frame.itertuples(index=False):
            masked = mask_content(row.content)
            tokens = masked.split()
            unseen = sum(token not in train_vocab for token in tokens)
            unseen_token.append(unseen > 0)
            unseen_full.append(masked not in train_full_strings)
            unseen_fractions.append(unseen / len(tokens) if tokens else 0.0)
        arr_token = np.asarray(unseen_token, dtype="float64")
        arr_full = np.asarray(unseen_full, dtype="float64")
        return {
            "share_message_unseen_token": float(arr_token.mean()),
            "share_full_masked_string_unseen": float(arr_full.mean()),
            "mean_fraction_unseen_tokens": float(np.mean(unseen_fractions)),
            "bins": [],
        }

    results = {}
    drain_metadata = json.load(open(METADATA_FILE, "r", encoding="utf-8"))
    for split_name, frame in frames.items():
        results[split_name] = one_split(frame)
        ordered = frame.sort_values(["chrono_idx"], kind="mergesort")
        bin_values = []
        for bin_index in range(10 if split_name != "train" else 100):
            start = bin_index * len(ordered) // (10 if split_name != "train" else 100)
            end = (bin_index + 1) * len(ordered) // (10 if split_name != "train" else 100)
            chunk = ordered.iloc[start:end]
            unseen_token = 0
            unseen_full = 0
            fractions = []
            for row in chunk.itertuples(index=False):
                masked = mask_content(row.content)
                tokens = masked.split()
                unseen = sum(token not in train_vocab for token in tokens)
                unseen_token += unseen > 0
                unseen_full += masked not in train_full_strings
                fractions.append(unseen / len(tokens) if tokens else 0.0)
            bin_values.append({
                "bin": bin_index + 1,
                "share_message_unseen_token": float(unseen_token / len(chunk)) if len(chunk) else 0.0,
                "share_full_masked_string_unseen": float(unseen_full / len(chunk)) if len(chunk) else 0.0,
                "mean_fraction_unseen_tokens": float(np.mean(fractions)) if fractions else 0.0,
            })
        results[split_name]["bins"] = bin_values

    # Train is sanity only: it has no unseen train-vocabulary events.
    return {
        "train_vocab_size": len(train_vocab),
        "train_full_masked_strings": len(train_full_strings),
        "splits": results,
    }


def train_rematch_failures_and_examples():
    train = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content", "is_anomaly"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    miner = build_miner(0.5)
    train_template_ids, _, _, empty_seen = train_miner(
        miner,
        train,
        progress_every=1000000,
    )

    cache = {}
    failures = []
    template_counts = Counter()
    empty_examples = []
    empty_count = 0
    for row in train.itertuples(index=False):
        content = "" if row.content is None else str(row.content)
        if content == "":
            original_id = train_template_ids[int(row.chrono_idx)]
            cluster = None
            template_id = -2
            empty_count += 1
            if len(empty_examples) < 10:
                empty_examples.append((int(row.chrono_idx), content, original_id, template_id))
        elif content in cache:
            matched_id = cache[content]
            original_id = train_template_ids[int(row.chrono_idx)]
            template_id = matched_id
            cluster = matched_id
        else:
            matched = miner.match(content, full_search_strategy="never")
            matched_id = int(matched.cluster_id) if matched is not None else -1
            cache[content] = matched_id
            original_id = train_template_ids[int(row.chrono_idx)]
            template_id = matched_id

        if original_id != template_id:
            failures.append((int(row.chrono_idx), content, original_id, template_id))
            template_counts[original_id if original_id >= 0 else ("EMPTY" if original_id == -2 else "UNMATCHED")] += 1

    mismatch_count = len(failures)
    if empty_count:
        template_counts["EMPTY"] += empty_count

    examples = [
        {
            "chrono_idx": chrono_idx,
            "raw_content": repr(content),
            "original_template_id": original_id,
            "match_template_id": matched_id,
        }
        for chrono_idx, content, original_id, matched_id in failures[:10]
    ]
    return {
        "train_messages": len(train),
        "failed_matches": mismatch_count + empty_count,
        "failed_match_rate": (mismatch_count + empty_count) / len(train),
        "examples": [
            {
                "chrono_idx": chrono_idx,
                "raw_content": repr(content),
                "original_template_id": original_id,
                "match_template_id": matched_id,
            }
            for chrono_idx, content, original_id, matched_id in (failures + empty_examples)[:10]
        ],
        "top_original_templates": [
            {"template": str(template), "count": count}
            for template, count in template_counts.most_common(5)
        ],
    }


def match_strategy_sensitivity():
    train = pd.read_parquet(
        SPLITS_DIR / "train_raw.parquet",
        engine="pyarrow",
        columns=["chrono_idx", "content", "is_anomaly"],
    ).sort_values(["chrono_idx"], kind="mergesort")
    miner = build_miner(0.5)
    _, _, _, empty_seen = train_miner(
        miner,
        train,
        progress_every=1000000,
    )

    results = {}
    for split_name in ("val", "test"):
        frame = pd.read_parquet(
            SPLITS_DIR / f"{split_name}_raw.parquet",
            engine="pyarrow",
            columns=["chrono_idx", "timestamp", "content", "is_anomaly", "component", "level"],
        ).sort_values(["chrono_idx"], kind="mergesort")
        results[split_name] = {}
        for strategy in ("never", "fallback", "always"):
            ids = {}
            unseen_count = 0
            cache = {}
            for position, row in enumerate(frame.itertuples(index=False), start=1):
                chrono_idx = int(row.chrono_idx)
                content = "" if row.content is None else str(row.content)
                if content == "":
                    template_id = -2 if empty_seen else -1
                elif content in cache:
                    template_id = cache[content]
                else:
                    cluster = miner.match(content, full_search_strategy=strategy)
                    template_id = int(cluster.cluster_id) if cluster is not None else -1
                    cache[content] = template_id
                ids[chrono_idx] = template_id
                if template_id == -1:
                    unseen_count += 1
                if position % 500000 == 0:
                    print(f"{strategy} parsing {split_name}: {position:,}")
            results[split_name][strategy] = {
                "unseen_count": unseen_count,
                "utr_events": unseen_count / len(frame),
            }
    return results


def main():
    print("===== PHASE 2B DIAGNOSTICS =====")
    print("Task A: sensitivity set verification")
    sensitivity, symmetric_diffs = sensitivity_sets()

    print("Task B: parser-independent novelty")
    token_novelty = parser_independent_novelty()

    print("Task C: train re-match and match strategies")
    rematch = train_rematch_failures_and_examples()
    strategies = match_strategy_sensitivity()

    report = {
        "phase": "2b",
        "exploratory": True,
        "drain3_version": version("drain3"),
        "sensitivity": sensitivity,
        "sensitivity_symmetric_diffs": symmetric_diffs,
        "parser_independent_novelty": token_novelty,
        "train_rematch_failures": rematch,
        "match_strategy_sensitivity": strategies,
    }
    SPLITS_DIR.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
