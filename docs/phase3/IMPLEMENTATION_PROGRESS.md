# HT-P3-001 implementation and verification

## Progress checklist

- [x] Isolated feature branch `feature/hypnotrust-phase3-research-studio` from `fcd9a5f5bc0d87745d48c6134421849039d4f438`.
- [x] Ten-section Streamlit application with English and Bulgarian labels.
- [x] Local recording registry, continuous EDF/EDF+ windows, attached hypnogram revisions and two deterministic demo recordings.
- [x] EEG visualization, spectrum, filtering, physical units and export.
- [x] Frozen Temporal v2 staging, optional V3b calibration and persistent v3 review queue.
- [x] Signal quality, robust deviations, event navigation and human review history.
- [x] Cohort comparisons, participant weighting and annotated/predicted N2–N3 trajectories.
- [x] Local HTML, CSV and JSON reports and explanatory respiratory/cognitive research views.
- [x] Startup, scientific methods, user guides and automated tests.
- [ ] Future work covers validated stage-aware review, CAP/SHHS ingestion, broader verification on approved development montages and clinical research validation.

## Executed on 2026-11-30

Windows 11 build 26300, Python 3.12.10 and Git 2.55.0.windows.2. The installed versions matched `requirements-studio.txt`: Streamlit 1.58.0, NumPy 2.5.0, SciPy 1.18.0, pandas 3.0.3, Plotly 6.8.0, MNE 1.12.1, edfio 0.4.13, scikit-learn 1.8.0, joblib 1.5.3 and PyYAML 6.0.3. Test runner was pytest 9.2.0. `python -B -m pip check` returned `No broken requirements found.` The available environment was used without installing packages.

From the feature root, use the Studio interpreter if it was provisioned by the launcher. The sandboxed run used a temporary MNE settings directory and disabled third-party pytest plugins.

```powershell
$env:PYTHONPATH = "$PWD;$PWD/src"
$env:_MNE_FAKE_HOME_DIR = [System.IO.Directory]::CreateTempSubdirectory('studio-test').FullName
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -B -m pytest -q -rs -p no:cacheprovider tests/studio
python -B -m pytest -q -rs -p no:cacheprovider tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
```

| Check | Observed result |
| --- | --- |
| Studio pytest suite | Exit 0, `18 passed in 8.24s`. Includes both synthetic records, app navigation and plotted data, upload form regression checks, quality flags, model staging and calibration, expert review persistence and bilingual exports. |
| Selected existing regression tests | Exit 0, `96 passed, 4 warnings, 10 subtests passed in 2.71s`. Four scikit-learn label-order warnings came from the existing EDF evaluation tests. |
| Windows startup | `.\run_studio.ps1 -Headless -Port 8768 -DataDirectory <demo folder outside Git>` started the service on `127.0.0.1:8768`. The demo store is separate from the default registry. |
| Browser workflow | At the local address, registered `BROWSER-TEST`, imported a generated EDF under the Synthetic EDF profile and attached its separate aligned EDF+ hypnogram. Verified manual and predicted stages, model uncertainty, navigation from an epoch to its EEG window, Bulgarian labels and the four laboratory spectrum tabs. The earlier disabled form submission and ambiguous active-recording label were corrected. |
| GitHub CLI transport check | `gh auth status` returned no logged-in GitHub hosts. The feature commits are local. |

The Studio model test ran the existing read-only prediction and calibration paths with model fitting patched to fail. The runtime files were `results/temporal_v2/sleep_stage_random_forest_temporal_v2.joblib`, `results/temporal_v2/sleep_stage_temporal_v2_features.json` and `results/calibration_v3b/calibrator_v3b.joblib`. The checked-out branch excludes frozen evaluation tables. Protected recordings and evaluation datasets were outside the test scope.

## Development recording check

A separate run used only the permitted local Sleep-EDF night 1 files `SC4001E0-PSG.edf` and `SC4001EC-Hypnogram.edf`. It registered the PSG in a temporary local store and attached the matched hypnogram. The test read 79,500 s, seven channels and 2,650 known epochs. Fpz-Cz was 100 Hz in µV. Annotated N2↔N3 at k=3 gave eight boundaries at `32250, 35790, 38760, 38910, 43710, 44520, 48300, 48780` seconds, one N2→N3 and seven N3→N2. A ±60 s interval produced 184 complete 10-second delta windows on the selected channel at a 5-second step. The run calculated spectrum metrics and generated the Bulgarian HTML stage report. Exit code 0.

To reproduce, set `HYPNOTRUST_SC4001_DIR` to the approved local directory containing those two specific files and use the same `PYTHONPATH` as above.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
@'
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from hypnotrust.studio.registry import Registry
from hypnotrust.studio.report import build_report, html_report
from hypnotrust.studio.signal_io import open_edf, read_window
from hypnotrust.studio.sleep import boundaries, delta_trajectories, recording_annotations
from hypnotrust.studio.spectral import describe

root = Path(os.environ["HYPNOTRUST_SC4001_DIR"])
with TemporaryDirectory(prefix="studio-dev-") as target:
    registry = Registry(Path(target))
    participant = registry.register("DEV-4001")
    with (root / "SC4001E0-PSG.edf").open("rb") as source:
        rec_id = registry.import_recording(participant, "SC4001E0-PSG.edf", source, "sleep_edf")
    with (root / "SC4001EC-Hypnogram.edf").open("rb") as source:
        revision = registry.attach_annotations(rec_id, "SC4001EC-Hypnogram.edf", source, confirmed=True)
    rec = registry.recordings()[0]
    stages = recording_annotations(registry, rec_id)
    ch = next(channel for channel in rec["channels"] if channel["label"] == "EEG Fpz-Cz")
    edf = open_edf(registry.raw_path(rec_id))
    sample = read_window(edf, ch, 35_000, 30)
    measured, _, _ = describe(sample.values, sample.fs)
    windows = delta_trajectories(edf, ch, stages["epochs"], 3, 60)
    del edf
    known = sum(row["stage"] != "Unknown" for row in stages["epochs"])
    times = [row["start"] for row in boundaries(stages["epochs"], 3)]
    assert rec["duration"] == 79_500 and len(rec["channels"]) == 7 and known == 2_650
    assert stages["provenance"]["revision"] == revision
    assert times == [32250, 35790, 38760, 38910, 43710, 44520, 48300, 48780]
    assert len(windows) == 184 and measured["band_power"]["delta"] is not None
    assert html_report(build_report(registry, rec, stages), "bg")
    print("SC4001 development", "known epochs", known, "boundaries", times, "windows", len(windows))
'@ | python -B -
```

These windows describe one recording and use Studio's documented spectral method. They are distinct from the historical E1 results.

## HT-P3-002 verification on Windows

The original demonstration store held three synthetic participants and three synthetic recordings. Two came from the built-in generator and one from the prior browser import test. The durable Studio registry did not yet exist. There was no participant cap. The first verified development import created nine participants, ten PSG recordings and ten matching annotation revisions from the MNE cache and PhysioNet.

The browser exercised all fourteen pages at 1366×768 and 1920×1080 without horizontal overflow in the main content or a rendered application exception. The screenshot pairs were captured in a separate synthetic store. At the detail rendering size of 1920×1080 the browser temporarily reserves part of its viewport, and its JPEG export for both laboratory images is 1920×1061. See the [design references and screenshots](UI_DESIGN_RESEARCH.md).

```powershell
python -B -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
```

Exit 0. The suite reported `118 passed, 4 warnings, 10 subtests passed in 10.28s`. The warnings are the existing scikit-learn class-order warnings in the legacy EDF evaluation tests. Coverage includes synchronized axes, exact flagged intervals, cohort identities and paired nights, idempotent imports and batch quality runs, checksum failures and resumed HTTP transfers in a simulated partial-response test.

The commands for current cohort counts, authorized data retrieval and missing-file recovery are in the [dataset workflow](DATASET_WORKFLOW.md).

### Completed cohort on 2026-12-01

The final local inventory reports 9 development participants, 18 registered PSGs, 18 verified corresponding hypnograms and 0 missing PSGs. All 18 recordings were imported successfully. Transfers of the second nights were completed after retrying interrupted downloads and checking the full official SHA-256 for each delivered file. The two nights per participant share one SC400–SC408 subject identifier. The original demonstration remains a separate synthetic store.

```powershell
python -B -m hypnotrust.studio.manage_dataset import
python -B -m hypnotrust.studio.manage_dataset quality --seconds 300
python -B -m hypnotrust.studio.manage_dataset inventory
```

In the final import, 16 PSG/annotation pairs were already present and 2 new pairs were added. The quality batch reused 16 runs and completed 2 new runs. A signal check opened each authorized recording and measured both EEG channels in the 30–60 s interval. All 18 yielded finite native-rate EEG, FFT, Welch PSD, a spectrogram and delta power. Each attached hypnogram had one row per complete 30-second epoch. These checks cover ingestion, display inputs and the stated time windows.

A separate clean snapshot of the committed source and three existing runtime assets opened an empty registry, showed Dataset Management and detected the frozen model. `pip check` returned `No broken requirements found.` The preserved baseline includes the legacy application, core methods, model weights and frozen results.

## HT-P3-003 full-recording verification on Windows, 2026-12-01

The full-recording run finished for all 18 authorized SC400–SC408 PSGs and both nights of all nine participants. The persisted job table reports 18 complete, 0 partial, 0 failed, 1,492,320 analyzed seconds (414.5333 h), and 278.39 seconds of recorded processing time across jobs. Each recording has 100% measured EEG-window coverage and 100% frozen staging coverage. The 414.5333 hours describe PSG time, including Wake. The completed run saved 72 core analysis revisions across quality, deviations, spectra and staging. Reference and respiratory observations saved another 18 revisions.

| Findings category | Count |
|---|---:|
| Invalid-sample or flatline signal quality issue | 0 |
| Potential technical artifact | 16,018 |
| Spectral deviation | 1,435 |
| Temporal deviation | 23,020 |
| Uncertain stage prediction | 9,954 |
| Annotated short N2↔N3 reversal | 402 |
| Sleep architecture observation | 18 |
| Respiratory sample observation | 18 |

These are individual evidence entries, including overlapping metrics on the same interval. The findings workspace groups intersecting intervals and preserves the original measurements and reviews. The respiratory observations describe a 30-second sample of the oro-nasal signal for each verified recording.

### Annotated N2↔N3 experiment

All 18 matched hypnograms and 36 EEG channel recordings contributed to the experiment. Counts are annotated transition boundaries before spectral window exclusions.

| Stability k | N2→N3 | N3→N2 |
|---|---:|---:|
| 1 | 371 | 338 |
| 2 | 108 | 96 |
| 3 | 43 | 47 |
| 5 | 19 | 24 |

At k=3 and n=9, the paired participant-level mean differences (+10 to +30 s minus −30 to −10 s) in absolute delta were +147.080 µV² on Fpz-Cz and +50.480 µV² on Pz-Oz for N2→N3, and −369.423 and −164.483 µV² for N3→N2. Relative delta changed in the same directions. The QA sensitivity analysis excluded 47 of 4,140 k=3 windows across both EEG channels and directions. The direction of each paired delta estimate held under that exclusion. Across the four stability conditions, the recorded windows fell within the EEG coverage. The verified companion hypnograms contained 11 unknown epochs, which interrupt known-stage runs. See the [Phase III methods](HT_P3_003_METHODS.md) for estimands and limits.

### Frozen model reliability on matched development annotations

There were 49,733 matches from 18 records and nine participants, with 11 unknown reference epochs excluded.

| View | Scored epochs | Accuracy | Macro F1 | Cohen's kappa | ECE | Brier | Log loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal V2 | 49,733 | 93.344% | .79379 | .86180 | .09064 | .11787 | .26097 |
| V3 retained | 39,790 | 98.902% | .82615 | .96242 | .06881 | .03231 | .10493 |
| V3b | 49,733 | 93.157% | .79109 | .85678 | .01352 | .10029 | .20952 |

The original V3 queue retains 80.007% of matched epochs and captures 2,873 of 3,310 Temporal V2 errors (86.798%). V3b reporting includes its own confidence queue, which captures 2,857 of 3,403 errors (83.955%) at 80.007% coverage. These metrics are descriptive and in-sample, with overlapping development provenance. The original Stage-aware V4 policy and artifacts are unavailable. The [methods and search evidence](HT_P3_003_METHODS.md) record the blocker.

### Commands and tests

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
$env:PYTHONIOENCODING='utf-8'
python -B -m hypnotrust.studio.full_night run
python -B -m hypnotrust.studio.full_night status
python -B -m hypnotrust.studio.cohort_analysis --output '../HT-P3-003 Cohort Results'
python -B -m hypnotrust.studio.findings --all-development
python -B -m hypnotrust.studio.reliability
python -B -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
python -B -m pip check
```

The cohort, observations and reliability commands returned exit code 0. The comparison exports include confusion matrices, a per-stage table, risk–coverage and participant summaries. The cohort exports include detailed and aggregated tables, a local SHA-256 manifest, Bulgarian and English reports, and two 300 DPI PNG and vector PDF figures. A frozen-staging run and report export for the approved SC400 night 1 produced both language versions of HTML, JSON, CSV and native PDF. Report coverage was 79,500 s and 100%, with separate reference and predicted timelines and three localized evidence plots. Each of the ten PDF pages was rasterized with Poppler and inspected.

The test command returned exit code 0 with `129 passed, 4 warnings, 10 subtests passed`. The warnings are the existing legacy EDF class-order warnings. The suite exercised fractional and multi-rate chunk equivalence, exact boundaries, cancellation, interruption and resume, hash verification, corruption, missing channels, zero MAD, protected scope, evidence grouping and localization, stage metrics, CAP synthetic schema and both report languages. In-memory compilation accepted 38 Python files, and `pip check` reported `No broken requirements found`. Executed with Python 3.12.10, Streamlit 1.58.0, NumPy 2.5.0, SciPy 1.18.0, pandas 3.0.3, edfio 0.4.13, MNE 1.12.1, scikit-learn 1.8.0, matplotlib 3.11.0 and pytest 9.2.0.

Streamlit AppTest switched the active EEG Laboratory recording through all 18 authorized PSGs. Each rendered five charts with data. The real registry also opened Dataset Management, Findings, Reliability, Report, Sleep, Quality, Deviations, Respiratory, Biomarkers and Cross-recording Analytics without application errors. An initial run exposed an optional baseline setting missing from the full-recording deviation payload. The fallback reads the persisted coverage scope and the regression suite now checks that page with a full-recording result. `run_studio.ps1 -Headless -Port 8773` served `/_stcore/health` with HTTP 200.

See the [PhysioNet CAP feasibility review](CAP_DATASET_REVIEW.md) and [proposed assignment manifest](CAP_PROPOSED_COHORT.json) for the additional respiratory endpoint prerequisites.

### Coverage and report provenance follow-up

The recording inventory displays separate quality and sleep-stage coverage. A revision saved for a selected interval appears as partial when its measured duration is shorter than the recording. The regression fixture analyzes 95 of 360 seconds for signal quality and 60 of 360 seconds for staging, and both are marked partial. Reports verify the managed EDF SHA-256 before plotting evidence. A synthetic source replacement suppresses the waveform and adds a localized explanation while retaining the saved finding and review.

The existing local results were verified again through the registry and Streamlit AppTest. All 18 rows displayed 100% for both coverage columns, covering 1,492,320 seconds and 72 saved core analyses. The SC400 night 1 report displayed three evidence plots from the verified file, separate reference and predicted timelines, and four export formats. The test command above returned exit code 0 with `130 passed, 4 warnings, 10 subtests passed`. The branch comparison against `main` is available on GitHub. Creating a draft PR requires an authenticated account with pull request write access. [Branch comparison](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/compare/main...feature%2Fhypnotrust-phase3-research-studio?expand=1)

## HT-P3-004 specialist review proof on Windows, 2026-12-01

Branch `feature/clinical-review-engine` starts from Phase III commit `cd18f279033586b2c31aad32761a87590f33f766`. Findings now provides bounded revision-scoped groups, separate machine evidence and human decisions, explainable priorities, unique-time budgets, a paginated queue, verified EEG and Welch previews and direct links to the Laboratory and selected report. Recording capabilities and all four offline export formats include explicit prerequisites and provenance in Bulgarian and English.

On the 18 authorized recordings, 50,865 original entries consolidated into 27,957 groups, with 461,565 s of unique elapsed coverage. This is a 45.04% reduction in review units. Matched reference staging supplied 49,733 epochs and 3,310 Temporal V2 disagreements. Simple confidence captured 86.77% at a common 20% epoch budget and the new explainable policy captured 85.71%. Five numerical tables reproduced byte-for-byte. The annotated N2↔N3 extension describes participant, night, channel and directional variation and the stability and QA sensitivities separately. Detailed outputs remain local. The descriptive development studies are in-sample.

All 18 approved nights rendered a populated timeline, EEG preview and spectrum. The live selected report offered four exports and the Laboratory rendered five charts. The selected test suite returned `142 passed, 4 warnings, 10 subtests passed`. The report samples and figures were visually checked. The CPU benchmark grouped and ranked the cohort in 1.80 s on its first pass and measured 24.26 MiB peak traced Python allocations. Stage-aware V4 and HT-P3-AUD-001 remained unavailable. Recording-level respiratory evaluation lacks its required inputs. [Handover](review_engine/HANDOVER.md) · [Test evidence](review_engine/TEST_EVIDENCE.md)

## HT-P3-004R backend completion, 2026-12-02

The review backend pins each recording, completed analysis and reference revision. It exposes native signal and display windows, reference and prediction hypnograms, measured spectral summaries, review budgets, group evidence, decision history and report export. Review writes validate group membership and use an expected latest revision. Fractional-time windows select only native samples within the request. The Workstation UX V2 work remains in its separate checkout. The interfaces are documented in the [Workstation handover](review_engine/UX_BACKEND_HANDOVER.md).

On 18 approved nights, seven exported tables and all source pins match the prior review experiment, including 50,865 evidence entries, 27,957 groups and 461,565 s of unique review coverage. The paired-night N2↔N3 table verifies the existing extension across eligible participants. In the sampled comparison, feature measurement took 1.886 s versus 3.416 s with the same 4,320 feature rows. The new stage read took 0.840 s versus 1.426 s with equivalent selected epochs. Local tests returned `150 passed, 4 warnings, 10 subtests passed`. The original dataset and output manifests are preserved. [Evidence, reproducibility and performance](review_engine/TEST_EVIDENCE.md#ht-p3-004r-follow-up-on-windows-2026-12-02)
