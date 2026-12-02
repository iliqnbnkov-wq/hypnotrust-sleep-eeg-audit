# Development cohort review experiment

The run includes 18 verified recordings from nine participants, 414.5333 hours. The preserved source collection contains 50,865 original entries. The default policy produces 27,957 groups, or 1.8194 entries per group, for a 45.04% reduction in review units. The per-recording union across the cohort is 461,565 s (128.2125 h) for both the original evidence and its groups in this run. It includes 11,444 complete epochs and touches 24,256 unique epochs. Group duration median is 5 s, Q75 is 15 s, and Q95 is 90 s. There are 18 explicitly marked over-cap singletons corresponding to indivisible original intervals. Group counts by participant range from 2,706 to 4,201, with 1.44 to 2.44 entries per group and 47,490 to 67,145 s of unique exposure.

| Queue | Groups |
| --- | ---: |
| Technical flags | 9,986 |
| Statistical deviations | 12,785 |
| Sleep-stage uncertainty | 4,748 |
| Reference observations | 420 |
| Respiratory observations | 18 |

The V2 epoch comparison includes 49,733 eligible epochs and 3,310 label disagreements. Reference stages and predicted stages have identical 30-second timestamps for the assessed epochs. All methods use the same number of 30-second epochs within each budget and do not read outcomes while ranking. Group experiments use distinct candidate groups per lane. They report the selected group count, unique elapsed exposure and category representation. Normalized magnitude is compared only inside the compatible technical or statistical lane. The five seeded random trials report means, population SD and ranges. Minute budgets and group-count budgets have separate coverage fields and interpretation.

| Review budget | Epochs | Unique h | Chronological capture | Random mean ± SD | Confidence capture | Explainable capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 2,487 | 20.725 | 2.39% | 4.89 ± 0.27% | 37.73% | 37.67% |
| 10% | 4,974 | 41.450 | 7.25% | 9.89 ± 0.37% | 62.63% | 60.97% |
| 20% | 9,947 | 82.892 | 15.53% | 19.49 ± 0.65% | 86.77% | 85.71% |

At 20% the review policy covers 2,837 errors and leaves 473 outside the selected intervals. Retained accuracy is 98.81%. Simple confidence covers 2,872 errors and leaves 438, with 98.90% retained accuracy. Simple confidence yields the highest error capture among the deterministic methods shown at all three percentages. The explainable policy also supports the distinct evidence lanes and explicit priority components. These results do not justify optimizing it against the same cohort and claiming independent validation.

Under the common 20% cohort budget, the nine participant-level capture rates ranged from 56.51% to 96.25% for simple confidence and from 55.56% to 95.83% for the explainable policy. The cohort budget does not allocate identical time per participant. Within the statistical deviation lane, a budget of five unique minutes selected 46 chronological, 36–47 seeded random, 12 normalized-magnitude and five explainable groups. Each policy realized 300 unique seconds. These counts describe the mix and group lengths selected under identical exposure.

## Reproduction and outputs

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
$env:PYTHONIOENCODING='utf-8'
python -B -m hypnotrust.studio.review_experiment --output '../HT-P3-004 Review Results/efficiency-reproduction'
```

The first run was pinned to `3c5968028dc806fe76ebdff6b4f6d14f4935cd00`. The reproduced delivery is under `../HT-P3-004 Review Results/efficiency-v2/`. The manifest records the implementation, configurations and hashes of each pinned source and reference. CSV exports include counts, percentage and minute budgets, true label matches, retained risk, group coverage and participant-level results. The participant and night details stay local. The performance measurement procedure is in [TEST_EVIDENCE.md](TEST_EVIDENCE.md). Evidence groups are operational research units. There are no reference pathological events or measured clinician-review times in this experiment.
