# Using HypnoTrust Research Studio

## Start on Windows

Open PowerShell in the feature checkout. With Python 3.12 on a new computer, the first-run command provisions a separate `.venv-studio` and validates its dependencies with `pip check`.

```powershell
.\run_studio.ps1 -Install
```

For later launches use `.\run_studio.ps1`. Use `-Port 8768` if the default port is busy. With `-Headless`, open the address shown in PowerShell. The application binds to the local address `127.0.0.1`.

## Complete a research workflow

1. Under **Participants**, create a code such as `R001`. In **Recording Library**, import an authorized de-identified EDF or EDF+ file or load the two labeled synthetic examples. Use **Dataset Management** for the approved SC400–SC408 cohort.
2. The newly imported manual recording becomes active. Change it in the sidebar or search the library. Inspect its channels, physical units, sample rates and missing signal types. If the PSG has a separate hypnogram, attach the matching EDF+ and confirm that the files describe the same recording.
3. In **EEG Signal Laboratory**, select channels, a start time and a window. Navigate in 30-second epochs or full windows. Stages, traces and flags share an elapsed time axis. Open events from the review queue. In **Spectral measurements**, inspect FFT, Welch PSD, the spectrogram and band powers. Save spectral measurements for the report. An optional filter shows the processed trace alongside the original.
4. In **Sleep Architecture**, select annotated or predicted stages. Run the existing staging model if its requirements are met. Select an epoch to open its EEG interval.
5. In **Signal Quality**, choose channels and bounds, then run a scan. **Abnormality Explorer** provides separate tabs for robust deviations, technical flags and uncertain stage predictions. Select an event to inspect its signal and save a review status and notes.
6. In **Research Analytics**, select the cohort, participants and recordings. Compare a shared EEG channel or compute delta trajectories around N2–N3 transitions. Export the comparison tables as CSV.
7. In **Intelligent Report**, choose English or Bulgarian and export HTML, JSON or CSV. The report lists any analyses still missing from the recording.

## Local data and settings

On Windows the default private store is `%LOCALAPPDATA%/HypnoTrust/ResearchStudio`. Pass `-DataDirectory` with a folder outside Git for a separate store. Downloads are saved by the browser. Use pseudonyms in research notes. Removing the local copy and its associated history requires explicit confirmation.

The top-right menu switches between the light and dark themes. **Settings** contains frequency bands and channel mapping defaults for future imports. **Documentation** contains the user guide, dataset workflow and scientific methods. Save quality thresholds from **Signal Quality**.

Studio is a research prototype. Findings and model decisions support expert inspection.
