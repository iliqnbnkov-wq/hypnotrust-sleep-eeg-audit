# Test and performance evidence

## Local environment

Windows 11 build 26300, Intel Core i5-12450H (8 cores, 12 logical processors), 34,049,875,968 bytes of physical RAM, and NVIDIA RTX 3050 Laptop GPU with 4 GiB VRAM. All recorded checks and experiments used the CPU. Python 3.12.10, Streamlit 1.58.0, Plotly 6.8.0, NumPy 2.5.0, SciPy 1.18.0, pandas 3.0.3, edfio 0.4.13, MNE 1.12.1, scikit-learn 1.8.0, Matplotlib 3.11.0 and pytest 9.2.0.

## Regression tests

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:PYTHONIOENCODING='utf-8'
$env:MPLCONFIGDIR=[System.IO.Directory]::CreateTempSubdirectory('ht34-mpl-').FullName
$env:_MNE_FAKE_HOME_DIR=[System.IO.Directory]::CreateTempSubdirectory('ht34-mne-').FullName
$env:QT_QPA_PLATFORM='offscreen'
python -B -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
python -B -m pip check
```

The Windows suite reported 142 passed, 4 warnings, and 10 passing subtests. The four warnings come from label ordering in the legacy EDF evaluation tests. The review comparison ranks saved Temporal V2 confidence and uses saved predicted labels, without computing the legacy evaluator's log-loss values. The dependency check returned `No broken requirements found.`

`tests/studio/test_review_core.py` exercises gap and span rules, incompatible evidence and participants, deterministic identifiers and scores, overlap and partial epochs, missing measurements, QA coverage, append-only history and regrouping. Its scale fixture contains 50,865 synthetic entries. `tests/studio/test_specialist_review.py` covers protected-scope rejection, capability and signal checks, matched epoch metrics, equal participant weighting, and bilingual scoped exports. The Streamlit test saves a synthetic group review and correction, opens its report and then transfers the selected interval to the EEG Laboratory.

Studio CI uses the same selectors and synthetic fixtures on Windows and Ubuntu, with read-only contents permission. It runs on pushes to the development and integration branches, and relevant pull requests into the integration branch or `main`.

## Live Windows checks

```powershell
.\run_studio.ps1 -Headless -Port 8774
Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8774/_stcore/health' -TimeoutSec 6
```

The app returned HTTP 200 with body `ok`. Streamlit AppTest selected both nights of all nine authorized participants in Findings. All 18 produced three populated Plotly charts each (timeline, EEG and Welch spectrum). Saving the selection and following the report button switched to the intended recording even when it differed from the active sidebar recording. Four download controls appeared. The jump to the EEG Laboratory carried the chosen interval and showed five charts. This local app check used only the authorized recordings and created no human reviews.

A local sample report selected 10 deviation groups from an approved development recording. Its total collection had 2,695 original entries and 1,239 groups. The export held 130 entries, a union of 350 s, 6 fully covered epochs and 20 intersecting epochs. Both languages generated HTML, JSON, CSV and offline PDF. Counts and scope were cross-checked from the generated files. All 14 pages across the two report PDFs and all four research plot pages were rasterized with Poppler and inspected. Each report PDF includes two separately labeled hypnograms and one localized EEG illustration.

The second review experiment reproduced the SHA-256 digests of the five numerical CSVs for epoch budgets, epoch results by participant, group budgets, group results by participant and retained risk. See the [experiment](REVIEW_BUDGET_EXPERIMENT.md) and [scientific methods](SCIENTIFIC_METHODS.md) for reproduction and source pins.

## CPU benchmark

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
$env:PYTHONIOENCODING='utf-8'
python -B -m hypnotrust.studio.review_bench --output '../HT-P3-004 Review Results/benchmark-reproduction'
```

The original benchmark used source revision `ee9ff5a8f86f39e66af399f08e7e9031661fbf71` and wrote `../HT-P3-004 Review Results/benchmark-v1/benchmark.json`. Its manifest includes the implementation digests and package versions. The measurement processed all 18 approved completed recordings from the existing local registry. It grouped and ranked one recording at a time, with the default policy and without applying personal review weight adjustments. Two passes used a high-resolution elapsed timer. The isolated third pass used Python allocation tracing and returned the same counts. For database loads and repeated native-rate window reads, five measurements supply the median. The reported byte sizes are UTF-8 encoded JSON sizes after decoding the SQLite payload. Traced Python allocation excludes native buffers, disk cache and process RSS.

| Operation | Measured result |
| --- | ---: |
| Group and rank 50,865 evidence entries across 18 recordings | 1.801 s first pass, 1.765 s second pass |
| Peak traced Python allocation during grouping | 25,437,120 bytes (24.26 MiB) |
| Full versus projected report input loading | 152.9 ms versus 44.1 ms median |
| Full versus projected decoded payload | 14,382,224 versus 405,009 bytes |
| Two-channel native 30 s EEG window | 34.1 ms first, 2.3 ms median of five repeats |
| Native samples and display points for that window | 6,000 samples and 2,400 display points |
| Full report preparation, JSON encoding, PDF generation | 0.534 s, 0.424 s, 1.455 s |

These are single-machine measurements made against the recorded development registry. Streamlit interaction latency and complete process memory were outside this benchmark.

## HT-P3-004R follow-up on Windows, 2026-12-02

The regression suite above ran against the backend implementation in `d7d3eb10ccaebb90f95ee3e9ad69f66190f44dc3`. It returned `150 passed, 4 warnings, 10 subtests passed in 50.82s` with exit 0. `pip check` returned `No broken requirements found.` The new checks cover ownership of analysis revisions, separate immutable reference and model series, fractional and empty native intervals, capture of native units, the integrated delta power of a known 2 Hz sine, an append conflict, and scope validation during export. The full-recording chunk, cancellation and resume tests also passed. The four warnings are from the existing legacy EDF evaluation tests.

The baseline reproducibly marked a group from one recording as quality-clear using a quality revision from a different synthetic recording. The same baseline returned samples at 0.000 and 0.010 s for the 100 Hz request `[0.002, 0.017)`. The respective regressions now assert a revision error and exactly the sample at 0.010 s. A synthetic 20 µV sine retained its RMS and approximately 200 µV² of delta power in display and native modes. The recording-scale feature pipeline preserves its original sample alignment rules.

The local benchmark script `../HT-P3-004R Verification/verify_backend.py` checked the current registry and wrote `backend_benchmark.json` alongside itself. Its scope was all 18 approved recordings with 1,492,320 analyzed seconds in saved complete jobs. The benchmark compared 120 five-second windows on both EEG channels per recording and alternated baseline and revised order across recordings. Each variant ran three times. Numerical equality held for all 4,320 feature rows and for all 360 selected reference and predicted epochs. The backend also demonstrated pinned spectra with µV² and relative fractions, strict fractional-time windows, and valid five-minute budgets across all 18 recordings.

| Workload | Baseline | HT-P3-004R |
| --- | ---: | ---: |
| Feature extraction in the sampled intervals, sum of per-recording medians | 3.416 s | 1.886 s |
| Stage loading for a five-minute view, sum of per-recording medians | 1.426 s | 0.840 s |
| Serialized stage payload across the 18 reads | 39,340,257 bytes | 51,014 bytes |

The baseline stage path decoded the full reference and full staging payloads before selecting the necessary epochs. The backend projected epochs in the requested interval. These measurements cover the sampled operations on this machine. Serialized payload size measures transport size. Previous completed analyses and frozen scientific artifacts remain the provenance for the study.

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
$env:PYTHONIOENCODING='utf8'
$env:MPLCONFIGDIR=[System.IO.Directory]::CreateTempSubdirectory('ht34r-data-').FullName
$env:_MNE_FAKE_HOME_DIR=[System.IO.Directory]::CreateTempSubdirectory('ht34r-mne-').FullName
$env:MPLBACKEND='Agg'
python -B '../HT-P3-004R Verification/verify_backend.py'
python -B -m hypnotrust.studio.review_experiment --output '../HT-P3-004R Verification/efficiency-checked'
```

Use a fresh output directory for another run. Python 3.12.10, NumPy 2.5.0, SciPy 1.18.0, edfio 0.4.13, Streamlit 1.58.0 and pytest 9.2.0 were measured. The study reproduced seven CSVs and every input pin from `efficiency-v2`. The paired-night analysis source digests matched the contracted HT-P3-003 files. See the [paired-night table](SCIENTIFIC_METHODS.md#paired-night-variability-in-ht-p3-004r) and [Workstation handover](UX_BACKEND_HANDOVER.md).
