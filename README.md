# Temporal Robustness and Explanation Faithfulness for Log Anomaly Detection

This project studies log anomaly detection under chronological shift and unseen log templates, using only the BGL log dataset from LogHub. Phase 1 prepares chronological splits and windows; later phases fit and freeze Drain3 on training data, evaluate classical and neural detection baselines, and assess explanation localization and faithfulness without using test data to choose thresholds or settings.

## Research questions

- **RQ1:** How does log anomaly detection perform under temporal shift and unseen log templates?
- **RQ2:** How do explanation localization and faithfulness behave under temporal shift?
- **RQ3:** Does the evaluation protocol control temporal leakage, parser fitting, threshold selection, and test-set use?

## Data

Download the BGL dataset from the [LogHub repository](https://github.com/logpai/loghub) and place the raw log at `data/raw/BGL.log` (the extracted file must be named exactly `BGL.log`). Do not commit any content from `data/`; raw and processed data, Parquet files, and binary parser state are ignored by Git.

## Environment

The local project environment was observed with Python 3.13.17. Other Python versions have not been independently verified. Dependencies are pinned in `requirements.txt`:

```text
numpy==2.5.5
pandas==3.1.2
pyarrow==26.0.1
matplotlib==3.11.2
pytest==9.2.0
drain3==0.9.11
scikit-learn==1.7.2
torch==2.15.0+cpu
scipy==1.18.1
jsonpickle==1.5.1
```

The configured Torch build is CPU-only (`+cpu`). The experiment and recorded runtimes are CPU-oriented; no GPU requirement is declared.

Install on Windows with the CPU wheel index enabled for the pinned Torch build:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

The documented install command was verified in a temporary Python 3.13.17 environment: installation succeeded, `pip check` was clean, and all 57 tests passed. The temporary environment was removed after validation.

## Run order and outputs

Run commands from the repository root in the order shown. Use `python -m ...` for package modules.

| Order | Command | Expected outputs | Recorded runtime |
|---|---|---|---|
| Phase 1: parse raw BGL, chronological split, window, EDA | `python run_phase1.py` | `data/processed/phase1_metadata.json`, `data/processed/splits/*_raw.parquet`, `data/processed/windows/*_windows.parquet`, `reports/figures/phase1_eda_summary.png` | not recorded |
| Window analysis | `python -m src.window_analysis` | `data/processed/window_density_analysis.json`, `reports/figures/window_density.png` | not recorded |
| Phase 2: fit Drain3 on train and transform splits | `python run_phase2.py` | `data/processed/phase2_metadata.json`, `data/processed/parsed/*_templates.parquet`, `data/processed/parsed/templates.json`, `data/processed/parsed/drain3_state.bin`, `reports/figures/phase2_utr.png` | Train parser fitting: 45.40 s in `phase2_metadata.json`; total Phase 2 runtime not recorded |
| Phase 2b diagnostics | `python -m src.phase2b_diagnostics`, then `python -m src.phase2b_exploratory` | `data/processed/phase2b_diagnostics.json`, `data/processed/phase2b_exploratory.json`, `data/processed/parsed/utr_sensitivity.json`, `reports/figures/phase2b_stratification.png` | not recorded |
| Phase 2c analysis | `python -m src.phase2c_analysis` | `data/processed/phase2c_fixes.json` | not recorded |
| Phase 3a baselines and strata | `python -m src.phase3a_baselines`, `python -m src.phase3a_strata_lookup`, then `python -m src.phase3a_complete` | `data/processed/phase3a_metrics.json`, `data/processed/phase3a_strata_lookup.json`, `data/processed/phase3a_complete.json/.csv`, `reports/figures/phase3a_metrics.png` | not recorded |
| Phase 3b training and aggregation | `python -m src.phase3b_train`, then `python -m src.phase3b_aggregate` | `data/processed/models/*.pt`, `data/processed/phase3b_scores_*_{val,test}.parquet`, `data/processed/phase3b_metrics.json`, `reports/figures/phase3b_metrics.png` | not recorded |
| Phase 3c explanation run | `python -m src.phase3c_run` | `data/processed/phase3c_scores_*.parquet`, `data/processed/phase3c_unit_metrics_*.json`, `data/processed/phase3c_metrics.json/.csv`, `reports/figures/phase3c_metrics.png` | Recorded total: 9,722.42 s (162.04 min); per-model elapsed times are in `data/processed/phase3c_metrics.json` |
| Phase 3c report build (reads saved results) | `python -m src.phase3c_report_build` | `data/processed/phase3c_report_*.csv/.json`, `data/processed/phase3c_report_tables.md`, `reports/figures/phase3c_report_figure.png` | not recorded |

Phase 3c timings are the recorded elapsed values from this project's run; they are not a promise of future runtime on different hardware.

## Tests

From the repository root, run the full suite with:

```powershell
python -m pytest
```

## Known limitations

- BGL labels are message-level anomaly tags, not root-cause annotations.
- Labels are derived from message content and may reflect content-label correlations.
- The study uses one dataset and one observed drift event.
- Drain3 is fitted on the training split only and then frozen.
- The experiment uses one chronological split and three neural seeds.
- Results do not establish generalization beyond BGL or to other drift regimes.

## Reproducibility notes

- The fixed Phase 1 random seed is 42; neural training uses seeds 42, 43, and 44. Phase 3c bootstrap/randomization settings and the explanation tie-break are frozen in `src/config.py`.
- The Drain3 configuration, masking rules, and window size are defined in `src/config.py`. Drain3 is fit on train only.
- Detection thresholds are selected using validation scores and then frozen for test evaluation; test data does not select thresholds.
- Data files are local inputs/outputs and are not part of the repository snapshot.
- `tools/build_results_index.py` reads JSON from `data/processed/` first, then falls back to `results_snapshot_compact/<basename>`, then to `results_snapshot_compact/large/<basename>.gz`. If split Parquet files are unavailable, Parquet-derived counts are reported as `NOT VERIFIED`.

## Citation placeholders

Replace each placeholder only after checking the relevant primary source.

- LogHub: **TODO verify citation**
- BGL (Oliner & Stearley): **TODO verify citation**
- Drain3: **TODO verify citation**
- Template-count and template-majority baselines: **TODO verify citation**
- Hashed TF-IDF and logistic regression: **TODO verify citation**
- Attention-based ranking (ATT): **TODO verify citation**
- Leave-one-out (LOO), random localization (RAND), and random-k: **TODO verify citation**
- Oracle top-k localization: **TODO verify citation**
- Spearman rank correlation, Jaccard agreement, and bootstrap confidence intervals: **TODO verify citation**
