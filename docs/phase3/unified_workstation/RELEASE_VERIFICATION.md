# HT-P3-008B Release verification

The release branch `feature/release-hardening` starts at `428e424e0c1b19514d4a10cf476d505cf5582960` on `feature/unified-workstation-integration`. Both operating-system jobs on that commit completed successfully. [Baseline Studio CI](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/runs/46883736731)

The release workflow verifies clean installs, Python syntax, loopback readiness and the first rendered screen of each entry point on Windows and Ubuntu. It runs the release benchmark on a one-hour generated recording and then runs the Studio and targeted compatibility suites. [Release branch CI](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/workflows/studio-ci.yml?query=branch%3Afeature%2Frelease-hardening)

## Clean installation and tests

Local run on 2 December 2026 using Windows 11 build 26300, an Intel Core i5-12450H with 12 logical processors and 31.7 GiB of RAM. A new Python 3.12.10 virtual environment used its own site-packages. Key versions were Streamlit 1.58.0, edfio 0.4.13, NumPy 2.5.0, SciPy 1.18.0, pandas 3.0.3, MNE 1.12.1, scikit-learn 1.8.0, Matplotlib 3.11.0 and pytest 9.2.0. `pip check` returned `No broken requirements found.`

Activation instructions are in the [Bulgarian guide](../USER_GUIDE_BG.md) and [English guide](../USER_GUIDE_EN.md). Run from the checkout root in the active, fresh Python 3.12 environment. The test scripts create their own temporary registries.

```text
python -B -m pip --isolated --disable-pip-version-check --no-input install --index-url https://pypi.org/simple -r requirements-studio.txt pytest==9.2.0
python -B -m pip check
python -B -m pip freeze
python -B scripts/studio_startup_check.py
```

For the remaining commands set `PYTHONPATH` to the root and `src` using the operating system's path separator. Use an empty registry outside the checkout, a temporary Matplotlib cache and the `Agg` backend. For example, on Windows PowerShell:

```powershell
$releaseTemp = Join-Path $env:TEMP ('hypnotrust-check-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $releaseTemp | Out-Null
$env:PYTHONPATH = "$PWD;$PWD/src"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:HYPNOTRUST_STUDIO_DATA = Join-Path $releaseTemp 'registry'
$env:MPLCONFIGDIR = Join-Path $releaseTemp 'matplotlib'
$env:_MNE_FAKE_HOME_DIR = $releaseTemp
$env:MPLBACKEND = 'Agg'
python -B -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
python -B scripts/studio_release_bench.py --synthetic-hours 8
python -B scripts/studio_release_bench.py --synthetic-hours 24
```

The Windows test run exited 0 with **175 passed, 10 subtests passed and 4 warnings** in 26.46 s. The warnings come from label ordering in the existing EDF evaluation tests. On Ubuntu set the corresponding `PYTHONPATH` with `export PYTHONPATH=.:src` and use the same test and benchmark commands.

## Startup and performance

Each startup measurement uses two fresh processes and an isolated empty registry. The health column measures process launch through HTTP 200 on `/_stcore/health`. The rendering column measures launch through a successful Streamlit AppTest render with the Lab navigation present. Timing stops before any data import.

| Entry point | HTTP ready | First render |
|---|---:|---:|
| Workstation `studio_ux.py` | 1.089 s | 2.540 s |
| Earlier Studio `studio.py` | 1.086 s | 2.397 s |

The synthetic workload generates two 100 Hz EEG channels and applies the existing 5 s window measurements, recording-level quality flags, deviations and spectral summaries. A separate process measures analysis and persistence, followed by 30 s native EEG windows, a 25-group queue and a selected-scope export in each format. The first window includes hash verification. The window and queue medians use three requests. Export time includes report preparation and formatting. The memory column is the peak resident working set of the measuring process, including analysis, queue and exports. Fixture generation and development copying occur in the separate preparation process.

| Workload | Channel windows analyzed | Analysis and save | Native window first / median | Queue median | JSON / CSV / HTML / PDF | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| 8 h synthetic | 11,520 | 1.656 s | 12.7 / 3.8 ms | 11.4 ms | 0.183 / 0.147 / 0.923 / 0.949 s | 231.32 MiB |
| 24 h synthetic | 34,560 | 4.942 s | 29.8 / 3.1 ms | 23.1 ms | 0.490 / 0.431 / 1.211 / 1.240 s | 280.38 MiB |
| 18 approved development nights, saved analyses | — | — | 37.8 / 3.4 ms | 89.9 ms | 0.235 / 0.218 / 0.448 / 1.015 s | 289.05 MiB |

The 24 h workload covered 86,400 s per channel and saved 598 entries. Its queue consolidated them into 202 groups and selected 125 unique seconds for 25 groups. The synthetic timing exercises signal analysis with a generated EDF and its embedded stages. Staging inference and full-night checkpoint-worker overhead are outside that measurement.

For the approved development cohort, the row shows the median across 18 nights (1,492,320 recording seconds). All 50,865 saved evidence entries and 27,957 groups were represented in the queues. Per-night queue medians ranged from 63.2 to 140.8 ms. PDF times ranged from 0.952 to 1.282 s. The read-only copy and digest checks took 3.194 s. Reproduction requires separately authorized local copies and an idle source registry:

```powershell
$developmentRegistry = Join-Path $env:LOCALAPPDATA 'HypnoTrust/ResearchStudio'
python -B scripts/studio_release_bench.py --development-source $developmentRegistry
```

The script selects only the 18 SC400–SC408 entries with the manifest source key, cohort, night, participant and PSG hash. It verifies source and copied PSGs, takes only manifest-matching reference rows and copies the latest complete analyses to a new temporary registry. Participant notes and human review history are omitted. The original database is opened read-only and its size and modification time are checked before and after the copy. These development timings are descriptive and in-sample. The development run uses saved analysis output and measures its retrieval and review.

## Release checks

- Protected labels were rejected at registration, input and annotation attachment. Sentinel streams verified rejection before reading their contents. Registry tests verified isolation of recording IDs, saved analyses and notes. Git trees are rejected as registry locations.
- A missing or replaced EDF disables native signal access. Full-report preview and exports retain saved revisions, findings and actual analyzed coverage, with an explicit signal-availability reason. A failed analysis is excluded from current evidence. Malformed EDF headers fail with a domain error and the failed upload is removed. Invalid registry duration or channel metadata is rejected before loading the waveform.
- In the Workstation, the inspector labels group priority separately from physical measurements. Detached synthetic findings stay on their fixture pages. Evidence revisions are checked inside the specialist-decision transaction, as is the observed decision revision.
- The export regression covers JSON, CSV, HTML and PDF in Bulgarian and English. Its selected budget carries the expected scope and unique time. The exports preserve physical units, reference annotation provenance, the saved model label and revision, the recording digest and human review state. A separate generated example covered 31 s across two groups. Eight pages per language were rendered using Poppler and inspected. PDF is a summary and evidence excerpt and the detailed formats contain the complete selected evidence.

The Workstation is a research release candidate for the tested scope. Live browser layout and accessibility acceptance, clinical validation, and performance outside the tested host and workloads remain open.
