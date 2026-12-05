# Sleep-EDF development cohort

Studio uses the Sleep-EDF Expanded 1.0.0 Sleep Cassette catalog. The published release contains 153 Sleep Cassette and 44 Sleep Telemetry PSGs across 100 participants. The automatic workflow is limited to subjects 0–8 in Sleep Cassette. The bundled manifest pins the exact PSG and hypnogram filenames and the official SHA-256 digests for 18 approved nights. [PhysioNet release](https://physionet.org/content/sleep-edfx/1.0.0/) · [Published checksums](https://physionet.org/files/sleep-edfx/1.0.0/SHA256SUMS.txt)

The importer probes exact names in the MNE cache, Studio's official download cache and any additional local directory supplied by the researcher. It validates file hashes before reading clinical signal structure. It groups both nights under each canonical ID from SC400 through SC408. The managed registry stores one recording per catalog night and the verified annotation revision. Files outside this catalog and existing imports without a matching source assignment are ineligible for automatic processing. An existing participant cohort or annotation conflict is reported for separate resolution.

## Local workflow

Open **Dataset Management** to see how many authorized PSGs exist locally, how many are imported, what is missing and which scans are complete. **Import available development nights** is idempotent. Local discovery uses filenames for availability. An import checks SHA-256, EDF readability and the PSG/hypnogram time grid. Its per-night status shows whether registration and annotations each succeeded.

**Download missing files from PhysioNet** is an explicit action. Downloads use HTTPS, accept the version-matched PhysioNet object host and have size, time and retry limits. An incomplete transfer can resume in the same attempt. An object becomes available only after its full checksum matches. The application opens independently of the downloader.

The default persistent store is `%LOCALAPPDATA%/HypnoTrust/ResearchStudio`. The download cache is the adjacent `SleepEDFDevelopment` directory. Both are outside Git. The first nights can also be found by default under `%USERPROFILE%/mne_data/physionet-sleep-data` when MNE has populated that cache. The library separates synthetic records, unclassified manual imports and verified development records. Validation, locked evaluation, and external cohorts have no automatic import or analysis in this release.

## Windows commands

Run these commands from the repository root. Use `.\.venv-studio\Scripts\python.exe` in place of `python` when the launcher has provisioned the environment.

```powershell
$env:PYTHONPATH = "$PWD;$PWD/src"
python -B -m hypnotrust.studio.manage_dataset inventory
python -B -m hypnotrust.studio.manage_dataset import
python -B -m hypnotrust.studio.manage_dataset download
python -B -m hypnotrust.studio.manage_dataset import
python -B -m hypnotrust.studio.manage_dataset quality --seconds 300
```

If the machine cannot reach PhysioNet reliably, obtain individual manifest files from the official release on a network that permits the transfer. Store them in a local directory and run the checked import against that directory. The inventory and importer recognize flat folders and the original `sleep-cassette` subfolder.

```powershell
python -B -m hypnotrust.studio.manage_dataset import --source 'D:\SleepEDFDevelopment'
python -B -m hypnotrust.studio.manage_dataset inventory --source 'D:\SleepEDFDevelopment'
```

The optional batch staging command is `python -B -m hypnotrust.studio.manage_dataset staging`. It reads only verified approved recordings and uses the frozen Temporal v2 artifact with the v3 queue. The quality command measures the specified interval from the beginning of each recording. Saved settings and results show that exact coverage. Repeating the same successful batch configuration reuses its result.
