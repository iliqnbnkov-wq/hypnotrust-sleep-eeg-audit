# HypnoTrust Research Studio architecture

## Application and storage

The Studio starts at `app/studio.py`. Streamlit routes the ten sections through `src/hypnotrust/studio/ui.py`. `ui_common.py` handles recording selection, navigation to signal intervals, tables and chart exports. `i18n.py` provides English and Bulgarian labels for the interface and generated reports. Signal ingestion, measurements, scoring and reporting can also run without Streamlit.

| Area | Implementation | Stored evidence |
| --- | --- | --- |
| Participants, recordings and settings | `registry.py`, `datasets.py`, `signal_io.py` | Pseudonymous IDs, profiles, native channel metadata, EDF SHA-256, notes, settings and annotation revisions |
| Windowing and exploratory spectra | `signal_io.py`, `spectral.py`, `ui_lab.py` | Selected channels, elapsed interval, physical units, bands, filters and measurements |
| Sleep staging | `sleep.py`, existing `core` and `hypnotrust.calibration` | Source, feature and model digests, calibration, review fraction and per-epoch predictions |
| Quality and deviations | `quality.py`, `ui_analysis.py` | Analysis ID, measured windows, baseline, thresholds, events and human review history |
| Multi-participant and clinical research | `research.py`, `sleep.py`, `ui_research.py` | Transition run settings and summaries, downloadable window and participant tables |
| Offline exports | `report.py`, `ui_research.py` | Traceable HTML, JSON and CSV reports plus downloadable Plotly HTML figures |

On Windows the default registry is `%LOCALAPPDATA%/HypnoTrust/ResearchStudio`. Set `HYPNOTRUST_STUDIO_DATA` or pass `-DataDirectory` to select a separate store. The registry refuses directories inside a Git working tree. An opaque recording ID names the local EDF copy. The SQLite database retains the SHA-256 and channel inventory. The original source stays at its current location. An optional matched EDF+ hypnogram is parsed into an annotation revision. Its derived grid and SHA-256 are retained without retaining the companion file or its header identifiers.

A streamed bounded import validates the file before moving it into the raw store. SQLite transactions protect analysis results, machine events and review history. A confirmed local recording removal deletes associated analysis, annotation and review rows. Source archives and previously downloaded reports have their own lifecycle. A Windows read handle from another process can delay removal.

## Scientific boundaries

The annotation and model layers each have an explicit source. The existing Temporal v2 feature and prediction paths produce model outputs. Studio's exploratory filters, spectra, quality thresholds and transitions operate as separate modules. Reports use the latest successful analysis of each kind with a traceable ID and retain missing sections as missing. Failed staging and quality attempts appear in history.

The Windows launcher reads its Streamlit settings from `app/.streamlit/config.toml`, binds to loopback and disables telemetry. EDF reads are lazy and keep native sampling rates. Plotly display reduction applies after measurements. Only the registry handle and trusted frozen artifact hashes are cached across web sessions. Report construction and figure exports work locally without external services.
