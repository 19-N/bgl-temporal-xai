import json
from collections import Counter

import pandas as pd


def parse_bgl_line(raw_line, raw_line_id):
    raw = raw_line.rstrip("\r\n")
    if not raw.strip():
        return None, "empty line"

    parts = raw.split(maxsplit=9)
    if len(parts) < 9:
        return None, f"expected 10 fields, got {len(parts)}"
    if len(parts) == 9:
        label, timestamp_text, date, node, time_text, node_repeat, log_type, component, level = parts
        content = ""
    else:
        label, timestamp_text, date, node, time_text, node_repeat, log_type, component, level, content = parts
    try:
        timestamp = int(timestamp_text)
    except (TypeError, ValueError):
        return None, "timestamp is not an integer"

    is_anomaly = int(label != "-")
    return {
        "raw_line_id": raw_line_id,
        "label": label,
        "timestamp": timestamp,
        "date": date,
        "node": node,
        "timestamp_text": time_text,
        "node_repeat": node_repeat,
        "log_type": log_type,
        "component": component,
        "level": level,
        "content": content,
        "is_anomaly": is_anomaly,
    }, None


def load_bgl(input_path):
    records = []
    malformed = []
    total_lines = 0

    with open(input_path, "r", encoding="utf-8", errors="replace") as source:
        for raw_line_id, raw_line in enumerate(source, start=1):
            total_lines += 1
            record, reason = parse_bgl_line(raw_line, raw_line_id)
            if record is None:
                malformed.append({
                    "raw_line_id": raw_line_id,
                    "reason": reason,
                })
            else:
                records.append(record)

    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise ValueError("No valid BGL records were parsed")

    was_sorted = bool(df["timestamp"].is_monotonic_increasing)
    df = df.sort_values(
        ["timestamp", "raw_line_id"],
        kind="mergesort",
        ascending=True,
    ).reset_index(drop=True)
    df["chrono_idx"] = df.index.astype("int64")

    normal_count = int((df["is_anomaly"] == 0).sum())
    anomalous_count = int((df["is_anomaly"] == 1).sum())
    alert_counts = Counter(
        df.loc[df["is_anomaly"] == 1, "label"].astype(str).tolist()
    )

    report = {
        "total_lines": total_lines,
        "valid_lines": len(df),
        "malformed_or_empty_lines": len(malformed),
        "normal_messages": normal_count,
        "anomalous_messages": anomalous_count,
        "overall_message_anomaly_ratio": anomalous_count / len(df),
        "timestamp_min": int(df["timestamp"].min()),
        "timestamp_max": int(df["timestamp"].max()),
        "distinct_alert_labels": len(alert_counts),
        "top_10_alert_labels": [
            {"label": label, "count": count}
            for label, count in alert_counts.most_common(10)
        ],
        "was_originally_chronologically_sorted": was_sorted,
        "malformed_lines": malformed[:100],
        "malformed_lines_truncated": len(malformed) > 100,
    }
    return df, report
