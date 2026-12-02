# Scientific methods

## Evidence, validity and review budgets

Evidence retains recorded measurements, method thresholds, units and analytical revisions. Grouping and interpretation rules are fixed in the [grouping policy](GROUPING_POLICY.md) and [priority policy](PRIORITIZATION_POLICY.md). A quality flag can affect scheduling but establishes neither a cause nor an abnormality. The quality assessment requires both the channels and the time span to be covered. A known intersecting flag is carried forward even at a coverage boundary. Spectral estimates use the existing Welch method at native sampling rate with a maximum four-second Hann segment and constant detrending. The review preview displays samples on the recording elapsed-time axis. Downsampling is for display, and spectra use the bounded native-rate samples.

The interface applies group budgets within a selected recording and current filters. The study also uses cohort budgets within a single lane and a separate fixed epoch grid for the frozen-stage comparison. For whole groups, elapsed exposure is the union of half-open intervals per recording. Connected touching intervals coalesce. A complete epoch must be wholly covered by that union. A touched epoch has a nonzero intersection and is counted once. Minute budgets skip a group when its added unique time exceeds the requested exposure. Remaining budget time is explicit.

## V2 epoch experiment

The program reads pinned complete V2 revisions after checking the authorized PSG hash and exact companion annotation grid. It considers known reference stages on the common 30-second grid. Rankings use the recorded confidence, normalized entropy or margin, and elapsed order. Reference labels supply evaluation errors after the rank is defined. Simple confidence ranks by ascending confidence. Chronology starts with the first canonical recording. The pseudorandom trials are deterministic for seeds 1701–1705. The proposed priority is fixed before scoring outcomes. Review percentages round up to a whole epoch. Error capture is the share of matched V2 errors inside the reviewed epochs. Retained risk is the share of errors among the remaining matched epochs. All results are in-sample, descriptive, and reflect the historical development provenance.

## N2↔N3 extension

The extension reads the existing authorized HT-P3-003 reference-annotated per-recording trajectories and their manifest. Source SHA-256 values are validated against the approved PSG and hypnogram catalog before processing. The two input files receive separate digests in the extension manifest. No new signal or predicted stages enter this analysis.

Within each recording, channel, direction, k and QA condition, average the five stored median powers centered at −30 through −10 seconds and at +10 through +30 seconds. The result is post minus pre. Both absolute and relative delta are assessed. Each estimate requires all ten centers. The main participant estimate gives equal weight to eligible nights.

Channel contrasts subtract Pz-Oz from Fpz-Cz on matched nights. The signed directional sum adds the two changes on the same night and channel. Zero indicates exact symmetry in magnitude when the directions have opposite signs. Night contrasts subtract the first night from the second within the same participant. The QA contrast subtracts the all-window estimate from the quality-clear estimate on matched nights. Contrast summaries use equal participant weights after forming within-person pairs. The figures and tables report the median, empirical quartiles and observed range. These are descriptions of this small development sample. Hypnogram scoring uses EEG features and influences the event definition. The contrasts do not isolate a causal direction or estimate clinical performance.

### Reproduce on Windows

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
$env:PYTHONIOENCODING='utf-8'
python -B -m hypnotrust.studio.n2n3_extension --source '../HT-P3-003 Cohort Results' --output '../HT-P3-004 Review Results/n2n3-reproduction'
```

Source revision for the delivered extension is `0ec68680fd7257e6eb8a18354de8437c043a88cc`. Local outputs are under `../HT-P3-004 Review Results/n2n3-extension-v1/`. The report, manifest, CSVs and vector figures cover nine participants and all 18 nights. There are 59 unavailable recording-level condition cells out of 288 possible cells.

| k=3 and all eligible windows | Participants | Median absolute change (µV²) | Q25 to Q75 (µV²) | Median relative change (pp) |
| --- | ---: | ---: | ---: | ---: |
| Fpz-Cz N2→N3 | 9 | +141.39 | +100.71 to +188.85 | +4.04 |
| Pz-Oz N2→N3 | 9 | +54.40 | +39.34 to +79.93 | +3.07 |
| Fpz-Cz N3→N2 | 9 | −389.86 | −433.24 to −219.60 | −6.29 |
| Pz-Oz N3→N2 | 9 | −155.65 | −183.17 to −148.16 | −12.01 |

For k=3 the median Fpz-Cz minus Pz-Oz contrasts are +101.41 µV² on entry and −233.30 µV² on exit across nine people. Matched signed directional sums have medians −276.95 and −112.24 µV² across eight people. The paired-night contrast includes eight participants for N2→N3 and seven for N3→N2. Median quality-clear versus all-window within-person contrasts were zero for all four k=3 channel-direction cells, with participant-level variation preserved in the full tables.

### Paired-night variability in HT-P3-004R

These are night 2 minus night 1 differences in the post-transition minus pre-transition delta change. Each row uses only participants with both nights eligible for the channel and direction. The IQR describes the paired participants. The relative column is in percentage points.

| k=3, all eligible windows | Participants | Median in µV² | Q25 to Q75 in µV² | Relative median in pp |
| --- | ---: | ---: | ---: | ---: |
| Fpz-Cz N2→N3 | 8 | +16.44 | −53.33 to +117.91 | −1.24 |
| Pz-Oz N2→N3 | 8 | −12.27 | −45.65 to +75.11 | −0.67 |
| Fpz-Cz N3→N2 | 7 | −91.25 | −360.70 to +184.12 | −0.71 |
| Pz-Oz N3→N2 | 7 | −30.82 | −234.98 to +1.96 | −6.58 |

The paired-night values come from the existing extension's `contrast_summary.csv` at revision `0ec68680fd7257e6eb8a18354de8437c043a88cc`. HT-P3-004R reads that output and verifies the two pinned source digests. The night-specific spread appears in all four empirical interquartile ranges. These descriptive differences are internal to the development cohort.
