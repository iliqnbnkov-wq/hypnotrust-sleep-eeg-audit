# Known limitations

## Research scope

HypnoTrust Research Edition is for research and educational use only. Clinical validation is outside the release evidence. Model predictions, uncertainty, technical flags and review priorities support human inspection. Review priority describes the order of technical inspection. Reference annotations, measured values and model predictions have different provenance and should be read in their respective views.

The development-cohort findings are descriptive and in-sample. Cohort results may depend on the channels available, recording quality, annotation coverage and the number of nights per participant. The historical training population, grouping and any overlap with development data remain unverified. [Scientific validation](SCIENTIFIC_VALIDATION.md)

## Temporal V3 research model

- Reference stages in Sleep-EDF are scored by Rechtschaffen and Kales (S3 and S4 merged into N3) by one scorer, not by AASM.
- The locked-test figure (75.93%, kappa 0.675) holds for a night window cut from the expert hypnogram. Without a hypnogram the development estimate (lights-off + 9 h) is 77.60% against 79.83%, and it was not checked on the locked test.
- SC410–SC419 (`secondary_external`) come from the same database and laboratory; they are a secondary held-out set, not an external validation.
- Tested only on healthy participants, Fpz-Cz, Pz-Oz and horizontal EOG at 100 Hz. Other montages and sampling rates are outside the tested conditions. [Model card](docs/MODEL_CARD_TEMPORAL_V3_BG.md)

## R04-F01 · P3 · Accepted for this candidate

The independent audit found that structurally incomplete JSON can pass the archive self-consistency check when no independent expected identifier is supplied. The audited case then failed during rendering with no report output. More complete structural validation is deferred to the next maintenance release. [AUD-R04 findings](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/2f529ddecc7dac7f289c4cc0b5e273a29a47e84e/audit/ht-p3-aud-r04/FINDINGS.json)

For every evidentiary archive:

1. At issuance, preserve the original JSON and register the report's `report_provenance.report_id` in a separately maintained, trusted record.
2. Before rendering or relying on an archive, supply that trusted value as `expected_report_id` to `load_report_archive`. Use the same identifier when rendering the restored report.
3. If reconciliation fails or an independent trusted identifier is missing, mark the archive unverifiable for evidentiary use and retain it unchanged.

The SHA-256 identifier verifies canonical content. Signer identity and authority require a separate trust mechanism. Legacy documents without verifiable identifiers can be retained as historical documents. Localized display fields are regenerated from canonical content. [Verification example](DEMONSTRATION_GUIDE_BG.md#проверка-на-json-архив)

## Signal and export limits

- Signal views depend on an accessible source EDF and valid metadata. Saved derived evidence may remain viewable when the native signal is unavailable. Assessments marked unavailable have no measured coverage. Values below the detection threshold are reported as such where an assessment was possible.
- A fixed snapshot pins evidence and specialist-decision revisions. A current-review export has its own execution-time provenance. Keep the report mode, recording identifier and scope with any quotation.
- PDF is a summary format. Use JSON and CSV for the structured evidence in the selected scope. Reproducible PDF byte comparisons apply to identical inputs and a pinned runtime. Ordinary exports retain real generation timestamps. Cross-platform PDF byte identity remains unverified. [Studio methods and limitations](docs/phase3/KNOWN_LIMITATIONS.md)
