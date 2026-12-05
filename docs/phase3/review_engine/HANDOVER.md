# HT-P3-004 handover

Development started at `cd18f279033586b2c31aad32761a87590f33f766` on the Phase III integration branch. This is a descendant of the specified historical reference `5670e456a17ee1404790e9f328ebbc6d15104650`. The development branch is `feature/clinical-review-engine`, based on `feature/hypnotrust-phase3-research-studio`.

## Using the application

From the repository in Windows PowerShell, run `.\run_studio.ps1 -Headless -Port 8774` and open [HypnoTrust Studio](http://127.0.0.1:8774).

Open Findings, choose a participant and recording, then select a queue and review budget. Open an event to inspect the trace, spectrum, measurements, eligibility and score breakdown. The EEG Laboratory button carries the active recording, channel and interval. Add specialist decisions, notes or corrections at the group level or on the original evidence. The two histories are separate. Save the current selection and use the report button to export it. Report also supports exports of all original evidence for its active recording.

## Implemented and verified

- A–E. Bounded grouping, deterministic dimensionless priorities, unique-time budgets, specialist review and bilingual explanations. Original measurements and revisions remain addressable. New append-only review tables preserve prior decisions.
- H–K. Eleven recording capability checks, full and selected HTML/PDF/CSV/JSON reporting, paginated queues, bounded verified EEG previews, and versioned frontend and future respiratory interfaces. The [integration contract](INTEGRATION_CONTRACT.md) includes synthetic examples and navigation contracts.
- Local proof includes [regression tests, live charts and runtime measurements](TEST_EVIDENCE.md). The live check exposed a duplicate Streamlit widget-state warning. The regression and repeated live check verify that transferring the selected interval works without that warning.

## Executed experiments

- F. The [review experiment](REVIEW_BUDGET_EXPERIMENT.md) used all 18 approved nights. It consolidated 50,865 evidence entries into 27,957 groups with 461,565 s of union coverage. Across 49,733 matched epochs, simple confidence covered 2,872 of 3,310 V2 disagreements at the 20% budget, compared with 2,837 for the proposed policy. Participant-level detail and the full comparison are local.
- G. The separate [annotated N2↔N3 extension](SCIENTIFIC_METHODS.md) used nine participants with repeated nights and examined both EEG channels, four stability values and the QA sensitivity. Figures, tables and provenance are under `../HT-P3-004 Review Results/n2n3-extension-v1/`. The experiment outputs and the sample reports are outside the repository. Development history overlaps with model development, so the results are descriptive and in-sample.

## Blocked or pending capabilities

A completed HT-P3-AUD-001 report was unavailable from the project materials and the GitHub search. Audit-specific remediation remains blocked on that source. The historical Stage-aware V4 source and authentic artifacts were unavailable. Current research scores carry their own version. The development recordings support respiration trace visualization. Respiratory event evaluation needs aligned expert references and additional recorded channels. A candidate detector and the new presentation layer are separate workstreams. Biomarker descriptors are exploratory and the approved analysis protocol remains pending. See [known limitations](KNOWN_LIMITATIONS.md).

## Change inventory

- Core review modules under `src/hypnotrust/studio` implement grouping, priority, budget, state, deterministic explanations, capabilities, signal windows and typed contracts. `findings.py` and `registry.py` supply revision-scoped evidence and queries.
- `ui_findings.py`, `ui_common.py`, `ui_research.py`, `i18n.py`, and `review_text.py` implement the specialist flow and bilingual copy. `report.py`, `report_figures.py` and `review_report.py` share export scope and values.
- `review_experiment.py`, `review_bench.py` and `n2n3_extension.py` contain the reproducible local analyses. The two new test modules and Studio CI exercise synthetic fixtures. Scientific, configuration and integration documentation are in this directory.

The exact committed inventory is available with `git diff --name-status cd18f279033586b2c31aad32761a87590f33f766 HEAD`. Compare the Phase III base and development branch on [GitHub](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/compare/feature%2Fhypnotrust-phase3-research-studio...feature%2Fclinical-review-engine?expand=1).
