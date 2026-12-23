import json

from .config import PROCESSED_DIR


def main():
    debug = json.load(open(
        PROCESSED_DIR / "phase3c_debug_tok_mismatch.json",
        "r",
        encoding="utf-8",
    ))
    report = {
        "status": "STOP",
        "reason": "Original TOK seed42 full forward does not reproduce every saved score within 1e-4; cached fix prohibited.",
        "stage_diffs": debug["stage_diffs"],
        "saved_score_reproduction": debug["saved_score_reproduction"],
        "20_window_equivalence": {
            "ran": False,
            "reason": "STOP before B equivalence because Task A.a failed",
        },
        "100_window_equivalence": {
            "ran": False,
            "reason": "STOP before 100-window equivalence",
        },
        "runtime_estimate": {
            "tok_original_path": {
                "loo_only_estimated_minutes": 130.17884221928028,
                "full_phase3c_estimate": "NOT VERIFIED",
            },
            "guard_limit_minutes": 90,
        },
        "root_cause": debug["root_cause"],
    }
    output = PROCESSED_DIR / "phase3c_debug_stop.json"
    with open(output, "w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
