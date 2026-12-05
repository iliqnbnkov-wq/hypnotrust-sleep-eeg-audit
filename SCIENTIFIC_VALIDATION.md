# Scientific validation · Research Edition v1.0.0-rc.1

The independent acceptance verdict for the product at `45de6e9ff1324ffafd0eca5f584ce55584983f06` was **PASS for controlled research integration**. The acceptance covers the research software and its documented limits. The release adds documentation and CI setup. [AUD-R04 report](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/2f529ddecc7dac7f289c4cc0b5e273a29a47e84e/audit/ht-p3-aud-r04/REPORT.bg.md) · [Release recommendation](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/2f529ddecc7dac7f289c4cc0b5e273a29a47e84e/audit/ht-p3-aud-r04/RELEASE_RECOMMENDATION.md)

## What the evidence supports

| Evidence | Supported interpretation |
| --- | --- |
| Synthetic verification | Known inputs test EDF ingestion, units and timestamps, spectral and QC measurements, finding consolidation and specialist decisions, revision isolation, bilingual exports and archive integrity. AUD-R04 recorded 151 passed archive checks, two observations about a single nonblocking P3 finding, and zero unexpected outcomes. |
| Development-cohort observations | The prior Workstation verification documented 18 authorized SC400–SC408 development nights, 1,492,320 recorded seconds, 50,865 stored evidence entries and 27,957 groups in the reported workload. These are descriptive, in-sample observations of previously saved analyses. The RC checks use synthetic data. [Prior verification](docs/phase3/unified_workstation/RELEASE_VERIFICATION.md) |
| Historical model provenance | The RC uses the frozen temporal V2 model, its feature schema and the frozen V3b calibrator. The manifest identifies their exact canonical bytes. The current workflow's subject-level isolation passes synthetic regression checks. Original model training membership and fold configuration remain unverified. [Model card](docs/model_card.md) |
| Clinical validation | Outside the acceptance and RC verification scope. Study design, validation in an intended population and clinical evaluation would require separately governed evidence. The research build makes no diagnostic or therapeutic claims. |

EDF stage annotations are a reference source. EEG and spectra have measured units and an analysis configuration. Model stages and uncertainty are derived predictions. Human review decisions preserve their own revision history. Review priority supports technical inspection. [Scientific methods](docs/phase3/SCIENTIFIC_METHODS.md)

## Independent audit record

The SHA links point to the original reports and their adjacent scripts and results. The accepted product tree and the audit evidence have separate revisions.

| Audit | Evidence commit | Published report | Scope |
| --- | --- | --- | --- |
| AUD-01 | `a2f8b9a4b19afc4bc621a6524d1a0e4edb4d72d3` | [audit/ht-p3-aud-01/REPORT.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/a2f8b9a4b19afc4bc621a6524d1a0e4edb4d72d3/audit/ht-p3-aud-01/REPORT.bg.md) | Signal measurement coverage and requested versus sampled interval boundaries. |
| AUD-02 | `c3b99779f5b477ff0ce15e5f92a249b66c5ec4bc` | [audit/ht-p3-aud-02/REPORT.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/c3b99779f5b477ff0ce15e5f92a249b66c5ec4bc/audit/ht-p3-aud-02/REPORT.bg.md) | Probability columns and validation, calibration metrics and reproducible ECE conventions. |
| AUD-03 | `2205eb2ca753b2697e329dd843c90245498e35ce` | [audit/ht-p3-aud-03/REPORT.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/2205eb2ca753b2697e329dd843c90245498e35ce/audit/ht-p3-aud-03/REPORT.bg.md) | Development-subject identity guards, participant-level folds and probability decoder checks. |
| AUD-04 | `15ba58889ad2d005d80139e3a6259d994fafd841` | [audit/ht-p3-aud-04-06/AUD-04.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/15ba58889ad2d005d80139e3a6259d994fafd841/audit/ht-p3-aud-04-06/AUD-04.bg.md) | Finding selection and review navigation as the active context changes. |
| AUD-05 | `15ba58889ad2d005d80139e3a6259d994fafd841` | [audit/ht-p3-aud-04-06/AUD-05.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/15ba58889ad2d005d80139e3a6259d994fafd841/audit/ht-p3-aud-04-06/AUD-05.bg.md) | Immutable report snapshots and current-review revisions. |
| AUD-06 | `15ba58889ad2d005d80139e3a6259d994fafd841` | [audit/ht-p3-aud-04-06/AUD-06.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/15ba58889ad2d005d80139e3a6259d994fafd841/audit/ht-p3-aud-04-06/AUD-06.bg.md) | Deterministic PDF rendering in a pinned runtime. |
| AUD-R01 | `26fef048254e1eac61cb5f160c226b74eb34c7aa` | [audit/ht-p3-aud-r01/REPORT.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/26fef048254e1eac61cb5f160c226b74eb34c7aa/audit/ht-p3-aud-r01/REPORT.bg.md) | Independent recheck of the first measurement and probability remediations. |
| AUD-R02 | `b564d5b2ee2791519d00bcefd9eca24f07d6e5a8` | [audit/ht-p3-aud-r02/REPORT.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/b564d5b2ee2791519d00bcefd9eca24f07d6e5a8/audit/ht-p3-aud-r02/REPORT.bg.md) | Independent subject-isolation and probability decoder recheck. |
| AUD-R03 | `3ab8ac236ba93c572689865b31ae80b245b6b563` | [audit/ht-p3-aud-r03/REPORT.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/3ab8ac236ba93c572689865b31ae80b245b6b563/audit/ht-p3-aud-r03/REPORT.bg.md) | Independent Workstation and report recheck, including the archive integrity finding. |
| AUD-R04 | `2f529ddecc7dac7f289c4cc0b5e273a29a47e84e` | [audit/ht-p3-aud-r04/REPORT.bg.md](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/2f529ddecc7dac7f289c4cc0b5e273a29a47e84e/audit/ht-p3-aud-r04/REPORT.bg.md) | Final acceptance of canonical archive verification and the prior remediations. |

AUD-R04 left R04-F01 open at P3. Evidentiary use requires an independently retained trusted report identifier. [Known limitations](KNOWN_LIMITATIONS.md)
