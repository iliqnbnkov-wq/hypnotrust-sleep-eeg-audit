# Using HypnoTrust Research Studio

## Install and start

Use Python 3.12. From the checkout root in PowerShell, check the version of `python`. The first run with `-Install` creates `.venv-studio`, installs the versions in `requirements-studio.txt` and runs `pip check`. This example uses a separate preview registry.

```powershell
python --version
$studioPreview = Join-Path $env:TEMP 'HypnoTrust-Studio-Preview'
.\run_studio.ps1 -Install -DataDirectory $studioPreview
```

Use the same data directory for later launches and omit `-Install`. Use `-Port 8768` if the default port is busy. With `-Headless`, open the local address shown in PowerShell. Use `-Legacy` to open the earlier Studio.

On Ubuntu, run the following from the checkout root with Python 3.12 and its `venv` module available.

```bash
python3.12 -m venv .venv-studio
source .venv-studio/bin/activate
python -m pip install -r requirements-studio.txt
python -m pip check
export HYPNOTRUST_STUDIO_DATA="$HOME/.local/share/HypnoTrust/ReleasePreview"
cd app
python -B -m streamlit run studio_ux.py --server.address=127.0.0.1 --server.headless=true --server.maxUploadSize=512 --browser.gatherUsageStats=false
```

## Complete a research workflow

1. Under **Participants**, create a code such as `R001`. In **Recording Library**, import an authorized de-identified EDF or EDF+ file or load the two labeled synthetic examples. Use **Dataset Management** for the approved SC400–SC408 cohort.
2. The newly imported manual recording becomes active. Change it in the sidebar or search the library. Inspect its channels, physical units, sample rates and missing signal types. If the PSG has a separate hypnogram, attach the matching EDF+ and confirm that the files describe the same recording.
3. In **EEG Signal Laboratory**, select channels, a start time and a window. Stages, traces and flags share a time axis in seconds from the beginning of the recording. The A and B measurement cursors use native samples and physical units. **Spectral measurements** shows FFT, Welch PSD, the spectrogram and band powers.
4. In **Sleep Architecture**, select annotated or predicted stages. Run the existing staging model if its requirements are met. Select an epoch to open its EEG interval.
5. In **Signal Quality**, choose channels and bounds, then run a scan. In **Findings**, choose a queue and a count, percentage or unique-time budget. Open a group in the Lab, inspect the original evidence and save a decision. Priority orders the technical review. If the evidence changes while the form is open, inspect the current group before saving again.
6. In **Research Analytics**, select the cohort, participants and recordings. Compare a shared EEG channel or compute delta trajectories around N2–N3 transitions. Export the comparison tables as CSV.
7. Open the selected groups from **Findings** in the report or choose the full recording scope. Export HTML, JSON, CSV or PDF in English or Bulgarian. PDF presents a summary and selected evidence examples. JSON and CSV include every evidence entry in the chosen scope. When an EDF is missing or damaged, saved analyses remain in the report and the signal is marked unavailable.

## Local data and settings

On Windows the default private store is `%LOCALAPPDATA%/HypnoTrust/ResearchStudio`. Pass `-DataDirectory` with a folder outside Git for a separate store. Downloads are saved by the browser. Use pseudonyms in research notes. Removing the local copy and its associated history requires explicit confirmation.

The top-right menu switches between the light and dark themes. **Settings** contains frequency bands and channel mapping defaults for future imports. **Documentation** contains the user guide, dataset workflow and scientific methods. Save quality thresholds from **Signal Quality**.

For a first check, open a synthetic recording. Compare the Lab window with the selected finding and verify the scope in the downloaded report. See the [release verification](unified_workstation/RELEASE_VERIFICATION.md) for reproduction commands, package versions, test results and measures.

Studio is a research prototype. Findings and model decisions support expert inspection.
