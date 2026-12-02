# HT-P3-007 unified scientific Workstation

The Integration branch starts at scientific backend `eeabb688c3b5276d0529fe901ce2e79749d64a28`. Checkpoint `307b849` copies the Workstation UX paths from `754034de0e0c88c51c4bdba6bb71bbf1f09e6176` without changing either source branch. Start the unified application with `run_studio.ps1` or `python -m streamlit run app/studio_ux.py`. The previous Studio remains available using `run_studio.ps1 -Legacy`.

## Recording and signal

- Select a recording in the sidebar. Its dataset and recording identity remain visible across modes.
- The Lab asks `ReviewBackend.signal` for native samples with the recording ID and digest. The backend verifies the EDF source and returns recording-relative elapsed seconds. The chart may use an envelope for display. Cursor amplitudes, time difference, absolute peak, RMS and peak-to-peak use the native samples in the inclusive A/B interval.
- The backend verifies the requested half-open signal range `[start, end)`. Lab, the complete hypnogram, and selected finding windows share the recording timeline. The Lab can overlay embedded or companion reference annotations with saved predictions. Their roles and revision metadata remain separate.
- Current EDF voltage conversion comes from the backend. The inspector displays measurement units and the original EDF unit when they differ.

## Findings, specialist review and reports

1. Open **Review → Findings** and select the active-recording source. Choose a queue and a count, percentage, unique-time or all-groups budget. The backend returns a ranked page and a selection describing the complete budget. The coverage counter uses the union of selected intervals.
2. Select a consolidated group. Inspect its dimensionless priority, contributing terms and factors, or open an individual evidence entry to see its physical unit, reference and source revision. Open the group in the Lab to inspect its signal window, then return to the same group.
3. Save a specialist decision and optional notes or correction. The backend appends the decision against the revision visible when the form opened. A concurrent change is shown before the next submission. The group history survives reopening the registry.
4. Open the selection in Report. The scientific backend produces HTML, JSON, CSV and PDF from the saved evidence revisions, filters, budget and group IDs. The export can include later specialist decisions for those same groups. If the analysis or annotation revisions change, return to Findings and select the current scope.
5. The standalone synthetic fixtures are clearly marked and cannot write decisions or enter a recording report. A synthetic EDF actually imported into the isolated registry can use the full workflow and is labeled synthetic in all scientific exports.

## Scope and limitations

Non-synthetic recordings use the existing backend eligibility checks. Their active specialist view is limited to the supported non-respiratory queues. The separate respiratory page can display the deterministic demonstration only. Real-recording respiratory analysis remains unavailable pending the approved module. The backend applies a per-window native sample cap and a maximum signal span of 300 seconds. A long finding can require more than one visible Lab window. Review budgets are scoped to a recording. Verification used no real or protected evaluation recordings, changed no frozen scientific methods and did not train models.

The standalone review fixture, scientific methods, and both source commits remain in their original branches. Clinical validation, screen-reader testing, and performance verification on real recordings remain outside this checkpoint.
