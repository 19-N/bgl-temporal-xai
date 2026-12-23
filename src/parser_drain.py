import json
import time

import jsonpickle
import pandas as pd
from drain3.template_miner import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.masking import MaskingInstruction

from .config import (
    DRAIN_DEPTH,
    DRAIN_SIM_TH,
    DRAIN_MAX_CHILDREN,
    DRAIN_MASKING_RULES,
    DRAIN_FULL_SEARCH_STRATEGY,
    SPLITS_DIR,
    PARSED_DIR,
)


def build_miner(sim_th=DRAIN_SIM_TH):
    config = TemplateMinerConfig()
    config.drain_depth = DRAIN_DEPTH
    config.drain_sim_th = sim_th
    config.drain_max_children = DRAIN_MAX_CHILDREN
    config.masking_instructions = [
        MaskingInstruction(pattern, mask)
        for pattern, mask in DRAIN_MASKING_RULES
    ]
    return TemplateMiner(config=config)


def train_miner(miner, train_frame, progress_every=250000):
    train_range = (int(train_frame["chrono_idx"].min()), int(train_frame["chrono_idx"].max()))
    template_ids = {}
    template_train_counts = {}
    template_anomalous_counts = {}
    empty_seen = False

    for position, row in enumerate(train_frame.itertuples(index=False), start=1):
        chrono_idx = int(row.chrono_idx)
        assert train_range[0] <= chrono_idx <= train_range[1]

        content = "" if row.content is None else str(row.content)
        if content == "":
            empty_seen = True
            template_id = -2
        else:
            result = miner.add_log_message(content)
            template_id = int(result["cluster_id"])

        template_ids[chrono_idx] = template_id
        template_train_counts[template_id] = template_train_counts.get(template_id, 0) + 1
        if int(row.is_anomaly) == 1:
            template_anomalous_counts[template_id] = template_anomalous_counts.get(template_id, 0) + 1

        if position % progress_every == 0:
            print(f"Training progress: {position:,} train messages")

    return template_ids, template_train_counts, template_anomalous_counts, empty_seen


def parse_frozen_split(miner, split_name, split_frame, empty_seen, cache=None):
    if cache is None:
        cache = {}

    template_ids = {}
    matched_count = 0
    unmatched_count = 0
    for position, row in enumerate(split_frame.itertuples(index=False), start=1):
        chrono_idx = int(row.chrono_idx)
        content = "" if row.content is None else str(row.content)

        if content == "":
            template_id = -2 if empty_seen else -1
        elif content in cache:
            template_id = cache[content]
        else:
            cluster = miner.match(content, full_search_strategy=DRAIN_FULL_SEARCH_STRATEGY)
            template_id = int(cluster.cluster_id) if cluster is not None else -1
            cache[content] = template_id

        if template_id >= 0:
            matched_count += 1
        else:
            unmatched_count += 1
        template_ids[chrono_idx] = template_id

        if position % 500000 == 0:
            print(f"Parsing {split_name}: {position:,} messages")

    return template_ids, matched_count, unmatched_count


def save_templates(miner, template_train_counts, template_anomalous_counts, output_dir):
    templates = []
    for cluster in miner.drain.clusters:
        cluster_id = int(cluster.cluster_id)
        templates.append({
            "template_id": cluster_id,
            "template": cluster.get_template(),
            "train_count": int(template_train_counts.get(cluster_id, 0)),
            "train_anomalous_count": int(template_anomalous_counts.get(cluster_id, 0)),
        })
    templates.sort(key=lambda item: item["template_id"])
    with open(output_dir / "templates.json", "w", encoding="utf-8") as destination:
        json.dump(templates, destination, indent=2, ensure_ascii=False)
    return templates

