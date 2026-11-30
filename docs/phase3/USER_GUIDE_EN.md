# Using HypnoTrust Research Studio

## Start on Windows

Open PowerShell in the feature checkout. With Python 3.12 on a new computer, the first-run command provisions a separate `.venv-studio` and validates its dependencies with `pip check`.

```powershell
.\run_studio.ps1 -Install
```

For later launches use `.\run_studio.ps1`. Use `-Port 8768` if the default port is busy. With `-Headless`, open the address shown in PowerShell. The application binds to the local address `127.0.0.1`.

## Complete a research workflow

1. Under **Participants and Recordings**, create a code such as `R001` and import an authorized de-identified EDF or EDF+ file. For a demo, load the two synthetic participants. The recording list identifies synthetic entries.
2. The newly imported recording becomes active. Change it in the sidebar as needed. Inspect its channels, physical units, sample rates and missing signal types. If the PSG has a separate hypnogram, use **Attach EDF+ hypnogram** and confirm the files describe the same recording.
3. In **EEG Signal Laboratory**, select channels and a time window. Inspect the waveform, optionally compare filtered and original traces, and explore FFT, Welch PSD, the spectrogram and band powers. Save the spectral measurements to include them in a report.
4. In **Sleep Architecture**, select annotated or predicted stages. Run the existing staging model if its requirements are met. Select an epoch to open its EEG interval.
5. In **Signal Quality**, choose channels and bounds, then run a scan. **Abnormality Explorer** provides separate tabs for robust deviations, technical flags and uncertain stage predictions. Select an event to inspect its signal and save a review status and notes.
6. In **Research Analytics**, select the cohort, participants and recordings. Compare a shared EEG channel or compute delta trajectories around N2–N3 transitions. Export the comparison tables as CSV.
7. In **Intelligent Report**, choose English or Bulgarian and export HTML, JSON or CSV. The report lists any analyses still missing from the recording.

## Local data and settings

On Windows the default private store is `%LOCALAPPDATA%/HypnoTrust/ResearchStudio`. Pass `-DataDirectory` with a folder outside Git for a separate store. Downloads are saved by the browser. Use pseudonyms in research notes. Removing the local copy and its associated history requires explicit confirmation.

**Settings and Scientific Documentation** contains frequency bands and channel mapping defaults for future imports. Save quality thresholds from **Signal Quality**.

Studio is a research prototype. Findings and model decisions support expert inspection.
