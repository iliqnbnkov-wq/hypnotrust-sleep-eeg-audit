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
