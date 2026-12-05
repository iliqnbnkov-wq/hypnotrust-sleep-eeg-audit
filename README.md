# HypnoTrust Research Studio

[Прочетете на български](README_BG.md)

**Research Edition · release candidate v1.0.0-rc.1**

Research and educational use only. The Studio makes no diagnostic or therapeutic claims.

HypnoTrust is a research workstation for reviewing sleep EEG. It brings EEG signals, reference hypnograms, spectral measurements, model predictions and specialist decisions into a single workflow. Model uncertainty and technical findings help order the review queue. Specialists can inspect the original evidence and preserve a record of their decisions.

## Start with synthetic recordings

1. Set up a fresh Python 3.12 environment and start the unified Workstation with a separate local registry. [Installation on Windows and Ubuntu](INSTALLATION_EN.md)
2. Open **Recording Library** and choose **Load synthetic demonstration recordings**.
3. Review a signal window in **EEG Laboratory**, run **Signal Quality**, and open the relevant group in **Findings**.
4. Save a review decision and export a report. **Immutable snapshot** pins the evidence and decision revisions. **Current review** uses the revisions available when the report is generated.

The Workstation supports compatible EDF and EDF+ recordings, native sampling frequencies and physical units, research staging with frozen model components, and JSON, CSV, HTML and PDF exports in English and Bulgarian. See the [English user guide](docs/phase3/USER_GUIDE_EN.md) and [scientific methods](docs/phase3/SCIENTIFIC_METHODS.md).

## Evidence and release scope

The candidate descends from the exact [accepted product revision](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/commit/45de6e9ff1324ffafd0eca5f584ce55584983f06). The [independent AUD-R04 report](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/2f529ddecc7dac7f289c4cc0b5e273a29a47e84e/audit/ht-p3-aud-r04/REPORT.bg.md) accepted this revision for controlled research integration. The [scientific validation record](SCIENTIFIC_VALIDATION.md) documents the scope of synthetic checks, development-cohort observations, historical model provenance and clinical validation.

Retain a separately stored, trusted report identifier for every evidentiary archive. See [known limitations](KNOWN_LIMITATIONS.md) for R04-F01 and how to verify an archive.

- [Release notes and verification checklist](RELEASE_NOTES_v1.0.md)
- [Changelog](CHANGELOG.md)
- [Machine-readable release manifest](RELEASE_MANIFEST.json)
- [Ръководство за демонстрация](DEMONSTRATION_GUIDE_BG.md)

The earlier V5d evaluation dashboard, its documentation and historical artifacts remain in the project history. The Workstation installation uses the release's three frozen runtime files. Start with the generated examples for the release demonstration. [Historical project README](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/45de6e9ff1324ffafd0eca5f584ce55584983f06/README.md) · [Model card](docs/model_card.md)
