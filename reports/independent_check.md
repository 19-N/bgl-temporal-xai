# Independent Phase 3c Check

Read-only recomputation from saved parquet inputs. No Phase 3c or window-analysis code was imported.

The test set was independently filtered to positive 100-message windows with anomaly fraction in (0, 0.5]. Its IDs were checked against `mixed_window_ids_test.parquet`. ATT ties were resolved by ascending position.

The per-seed rows have no supplied per-seed target; benchmark comparisons therefore appear on the 3-seed mean rows.

| number | expected | recomputed | difference | MATCH/MISMATCH |
| --- | --- | --- | --- | --- |
| Seed 42: mixed test windows | n/a | 336.000 | n/a | n/a |
| Seed 42: analytic random HR@1 | n/a | 0.136 | n/a | n/a |
| Seed 42: TOK ATT raw HR@1 | n/a | 0.792 | n/a | n/a |
| Seed 42: TOK ATT improvement over random | n/a | 0.655 | n/a | n/a |
| Seed 42: ID ATT raw HR@1 | n/a | 0.393 | n/a | n/a |
| Seed 42: ID ATT improvement over random | n/a | 0.256 | n/a | n/a |
| Seed 42: paired ID minus TOK improvement | n/a | -0.399 | n/a | n/a |
| Seed 42: stratum C ID top-1 template -1 share | n/a | 0.607 | n/a | n/a |
| Seed 42: paired bootstrap 95% CI lower | n/a | -0.458 | n/a | n/a |
| Seed 42: paired bootstrap 95% CI upper | n/a | -0.336 | n/a | n/a |
| Seed 43: mixed test windows | n/a | 336.000 | n/a | n/a |
| Seed 43: analytic random HR@1 | n/a | 0.136 | n/a | n/a |
| Seed 43: TOK ATT raw HR@1 | n/a | 0.801 | n/a | n/a |
| Seed 43: TOK ATT improvement over random | n/a | 0.664 | n/a | n/a |
| Seed 43: ID ATT raw HR@1 | n/a | 0.438 | n/a | n/a |
| Seed 43: ID ATT improvement over random | n/a | 0.301 | n/a | n/a |
| Seed 43: paired ID minus TOK improvement | n/a | -0.363 | n/a | n/a |
| Seed 43: stratum C ID top-1 template -1 share | n/a | 0.652 | n/a | n/a |
| Seed 43: paired bootstrap 95% CI lower | n/a | -0.414 | n/a | n/a |
| Seed 43: paired bootstrap 95% CI upper | n/a | -0.309 | n/a | n/a |
| Seed 44: mixed test windows | n/a | 336.000 | n/a | n/a |
| Seed 44: analytic random HR@1 | n/a | 0.136 | n/a | n/a |
| Seed 44: TOK ATT raw HR@1 | n/a | 0.762 | n/a | n/a |
| Seed 44: TOK ATT improvement over random | n/a | 0.625 | n/a | n/a |
| Seed 44: ID ATT raw HR@1 | n/a | 0.429 | n/a | n/a |
| Seed 44: ID ATT improvement over random | n/a | 0.292 | n/a | n/a |
| Seed 44: paired ID minus TOK improvement | n/a | -0.333 | n/a | n/a |
| Seed 44: stratum C ID top-1 template -1 share | n/a | 0.603 | n/a | n/a |
| Seed 44: paired bootstrap 95% CI lower | n/a | -0.390 | n/a | n/a |
| Seed 44: paired bootstrap 95% CI upper | n/a | -0.274 | n/a | n/a |
| 3-seed mean: mixed test windows | 336.000 | 336.000 | +0.000 | MATCH |
| 3-seed mean: analytic random HR@1 | 0.136 | 0.136 | +0.000 | MATCH |
| 3-seed mean: TOK ATT raw HR@1 | 0.785 | 0.785 | +0.000 | MATCH |
| 3-seed mean: TOK ATT improvement over random | 0.648 | 0.648 | +0.000 | MATCH |
| 3-seed mean: ID ATT raw HR@1 | 0.420 | 0.420 | +0.000 | MATCH |
| 3-seed mean: ID ATT improvement over random | 0.283 | 0.283 | +0.000 | MATCH |
| 3-seed mean: paired ID minus TOK improvement | -0.365 | -0.365 | +0.000 | MATCH |
| 3-seed mean: stratum C ID top-1 template -1 share | 0.600 | 0.621 | +0.021 | MISMATCH |
| 3-seed mean: paired bootstrap 95% CI lower | -0.411 | -0.409 | +0.002 | MATCH |
| 3-seed mean: paired bootstrap 95% CI upper | -0.321 | -0.319 | +0.002 | MATCH |

Paired bootstrap: 1,000 window-level resamples, NumPy generator seed 42; each resample keeps ID/TOK hits paired and averages paired differences across seeds.

## Mismatch notes

The only aggregate mismatch is the stratum C share: 0.621 versus the approximate 0.600 benchmark (difference +0.021, exceeding the strict 0.005 tolerance). Per-seed shares are 0.607, 0.652, and 0.603. The likely cause is that the 'about 60%' target is a rounded qualitative benchmark; a materially different exact target would imply a different stratum/unseen-fraction definition. The 336-window set, random baseline, both localization HRs and improvements, paired difference, and bootstrap CI all match. No saved result files were changed.
