# Protocol amendment 3: external check of the frozen Temporal V3 on Sleep-EDF Sleep Telemetry

Approved by the project owner on 2026-12-20 ("добре дай да направим тоя тест", item 5 of the thesis
readiness assessment). Written and committed **before any Sleep Telemetry PSG or hypnogram was downloaded**.
Only the two public metadata files below were read to fix the recording list. Nothing here is changed after
seeing results.

## What stays untouched

- Frozen Temporal V3 `hgb+hmm`: `results/temporal_v3/temporal_v3_hgb_hmm.joblib`,
  SHA-256 `a8a57def990f7a2abbd4dc6f41ca73fd04c0f569b89d190514b1416343796484`.
- Frozen Temporal V2 baseline: `results/temporal_v2/sleep_stage_random_forest_temporal_v2.joblib`,
  SHA-256 `e9f22f087743cbd32b50a73d7368493c9c003fa90364d442526a7b13eae5dcb9`.
- `LOCKED_SPLIT.json` (SHA-256 `00cf05a0…590c7a`), the spent Sleep Cassette locked test and its published
  result (75.93 %, kappa 0.675). The cassette sets are not read by this check.
- No model, temperature, HMM transition, threshold, feature or window is fitted, tuned or chosen on these data.

## Data

- Sleep-EDF Expanded 1.0.0, `sleep-telemetry` (PhysioNet, public, ODC-BY 1.0): 22 participants with mild
  difficulty falling asleep, hospital recordings, Fpz-Cz, Pz-Oz and horizontal EOG at 100 Hz, R&K scoring.
  Each participant has two nights: one after placebo, one after temazepam.
- Recording list: `ST_LOCKED_LIST.json`, SHA-256 (LF bytes)
  `e9cc487af1f0b814c9499b14afd861ab057d7e554955ce0a0b4b729da8ff878b`, built by
  `scripts/v3_external/lock_st_list.py` from the official `SHA256SUMS.txt` and `ST-subjects.xls`
  (SHA-256 `b377133e…267758`, matching `SHA256SUMS.txt`). Only subject, placebo night, temazepam night and
  lights-off were read from the sheet; age and sex were not read or stored.
- 44 recordings, 88 files, each with its official SHA-256. A file whose SHA-256 differs is not used.
- Participants: ST701, ST702, ST704–ST722, ST724 (22; there is no ST703 or ST723 in the dataset).
- The CLAUDE.md rule "subject 9 is holdout only" concerns cassette subject SC409 in the V1/V2 work; ST709 is a
  different person in a different dataset, and nothing is fitted here anyway.

## Sets

- **Primary: placebo nights** (22 recordings, one per participant).
- **Secondary: temazepam nights** (22 recordings), reported separately. A benzodiazepine changes the sleep
  EEG (for example more spindle and beta activity), so the two are never pooled into one headline number.

## Input window and features (same as the locked test)

- `scripts/v3_expanded/extract_features.py::extract_one`, unchanged: the 13 Baseline v1 features from the
  repository code, temporal context t−2…t+2, window from 60 epochs (30 min) before the first to 60 epochs
  after the last N1–REM epoch of the expert hypnogram; S3 and S4 merged into N3; Movement and `?` epochs
  dropped after the context is built.
- This window uses the expert hypnogram, as in the locked test. Its limits are the ones stated in amendment 2.
  The lights-off times are recorded in the list but not used.
- V3 decodes each recording with its frozen HMM; V2 takes the forest's most probable class, as in the
  locked test (`scripts/v3_expanded/freeze_and_evaluate.py::predict` and `v2_predict`).

## Metrics (per set, per model)

- Accuracy and Cohen's kappa with 95 % participant-level bootstrap intervals, Macro-F1 with the same
  bootstrap interval, per-stage precision, recall and F1, the confusion matrix, per-participant accuracy.
- Bootstrap: participants resampled with replacement, 2000 replicates, seed 20261216 (as the locked test).
- ECE, one definition: `v3lib.ece` (top-label, 15 equal-width confidence bins, weighted
  |accuracy − mean confidence|), the definition behind the locked-test ECE 0.014. V3 on the temperature-scaled
  HGB probabilities before HMM decoding; V2 on the raw forest probabilities.
- Accuracy at 80 % coverage as in `v3lib.metrics`.
- No success threshold is applied: the result is descriptive.

## If a recording cannot be used

A recording whose files fail the SHA-256 check, lack one of the three channels, are not 100 Hz, or whose
hypnogram has no N1–REM epoch is not repaired or substituted. It is listed in the report with the reason, and
the condition is evaluated on the remaining recordings. The rule, features and models are not changed.

### Addendum A (2026-12-20, during feature extraction, before any model was run on ST)

The first extraction stopped at ST704 night 1 (placebo): the unchanged repository feature code
(`core.feature_extraction.extract_baseline_features_from_raw`) refuses a recording whose relative band powers
come out NaN. In this file some 30 s epochs are almost flat (standard deviation about 7e-21 V on all three
channels, a recorder gap), which gives 0/0. The rule above is applied as written in spirit: such a recording is
not repaired (no interpolation, no change to the feature code), it is excluded, listed in the report with the
error, and the condition is evaluated on the remaining recordings. The extraction script now records the
refusal and continues instead of stopping. No model output had been computed when this was written.

### Addendum B (2026-12-20, owner's choice "А", before any model was run on ST)

Applying addendum A excluded 36 of 44 recordings: Sleep Telemetry files end with zero-padded stretches (the
recorder stopped) and some have short gaps, and one zero-power epoch makes the feature code refuse the whole
recording. Of about 43,000 scored epochs only 45 lie on zero signal. Options were put to the owner (A remove
zero-signal epochs; B evaluate the 8 recordings that pass; C report infeasible); the owner chose A. Addendum B
replaces addendum A for this reason only:

1. Features are computed with the same repository helpers, in the same order, as
   `extract_baseline_features_from_raw`, without its final whole-recording NaN refusal
   (`evaluate_st.py::baseline_without_nan_check`).
2. The window (first/last N1–REM epoch ± 60 epochs) is set on the full epoch sequence exactly as before.
3. A **zero-signal epoch** is an epoch whose features are NaN, which the code produces only when the 0.5–30 Hz
   power of a channel is exactly zero. Inside the window such epochs are removed from the model input and from
   scoring; the temporal context is then built on the remaining epochs, and unscored epochs are dropped as before.
4. Every removed epoch, and every removed scored epoch, is listed per recording in the report.
5. Parity check before evaluation: on ST701 night 1, ST724 night 2 and SC4001 (no zero-signal epochs) the new
   extraction is identical to `extract_features.extract_one` (exact frame equality; 1092, 939 and 841 epochs).

6. Implementation note (same day, before any model run): the first addendum-B extraction refused six recordings
   with a mid-night gap because the context builder requires consecutive epoch numbers. As point 3 says, the
   context is built over the remaining epochs: they are numbered consecutively for the builder and the original
   numbers are restored afterwards. Parity in point 5 still holds exactly.

A recording the code still refuses for another reason stays excluded as in the rule above. Models, features,
the window rule and the metrics are unchanged.

## Procedure

1. Commit this amendment, `ST_LOCKED_LIST.json` and `scripts/v3_external/` (done before step 2).
2. `evaluate_st.py download <data_dir>`: fetch the 88 files, verify each SHA-256.
3. `evaluate_st.py extract <data_dir> <work_dir>`: feature tables per condition, with their SHA-256.
4. `evaluate_st.py evaluate <work_dir>`: once. A marker file blocks any rerun; the frozen models and the
   locked list are checked by SHA-256 first.
5. Report every number in `results/st_external_report.json` and a short Bulgarian summary, whatever the
   result.

## Reading the result

Research result on a population with mild difficulty falling asleep, recorded in hospital; not clinical
validation and not a diagnosis tool. It describes how the frozen model transfers to a second public cohort
with the same montage. It does not change the model, the locked-test result or any threshold.
