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
