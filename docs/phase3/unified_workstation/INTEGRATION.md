# HT-P3-007 unified scientific Workstation

The integration branch `feature/unified-workstation-integration` starts at scientific backend `eeabb688c3b5276d0529fe901ce2e79749d64a28`. Checkpoint `307b849` copies the Workstation UX paths from `754034de0e0c88c51c4bdba6bb71bbf1f09e6176`. The unified commit used for release verification is `428e424e0c1b19514d4a10cf476d505cf5582960`. See the user guides for [Windows and Ubuntu in English](../USER_GUIDE_EN.md) or [Bulgarian](../USER_GUIDE_BG.md), and the [release verification](RELEASE_VERIFICATION.md) for evidence.

## Recording and signal

- Select a recording in the sidebar. Its dataset and recording identity remain visible across modes.
- The Lab asks `ReviewBackend.signal` for native samples with the recording ID and digest. The backend verifies the EDF source and returns recording-relative elapsed seconds. The chart may use an envelope for display. Cursor amplitudes, time difference, absolute peak, RMS and peak-to-peak use the native samples in the inclusive A/B interval.
- The backend verifies the requested half-open signal range `[start, end)`. Lab, the complete hypnogram, and selected finding windows share the recording timeline. The Lab can overlay embedded or companion reference annotations with saved predictions. Their roles and revision metadata remain separate.
- Current EDF voltage conversion comes from the backend. The inspector displays measurement units and the original EDF unit when they differ.

## Findings, specialist review and reports

1. Open **Review → Findings** and select the active-recording source. Choose a queue and a count, percentage, unique-time or all-groups budget. The backend returns a ranked page and a selection describing the complete budget. The coverage counter uses the union of selected intervals.
2. Select a consolidated group. Inspect its dimensionless priority, contributing terms and factors, or open an individual evidence entry to see its physical unit, reference and source revision. Open the group in the Lab to inspect its signal window, then return to the same group.
3. Save a specialist decision and optional notes or correction. The backend checks the visible evidence and decision revisions in the write transaction. Refresh the group if another decision or analysis was saved. The group history survives reopening the registry.
4. Open the selection in Report. The scientific backend produces HTML, JSON, CSV and PDF from the saved evidence revisions, filters, budget and group IDs. The export can include later specialist decisions for those same groups. If the analysis or annotation revisions change, return to Findings and select the current scope.
5. Standalone synthetic fixtures stay on their fixture pages. To use the full review and export workflow on synthetic data, import a synthetic EDF into the isolated registry. Its provenance identifies it as synthetic.

## Scope and limitations

Non-synthetic recordings use the existing backend eligibility checks. Their active specialist view is limited to the supported non-respiratory queues. The separate respiratory page has a deterministic demonstration. Real-recording respiratory analysis remains unavailable pending the approved module. The backend applies a per-window native sample cap and a maximum signal span of 300 seconds. A long finding can require more than one visible Lab window. Review budgets are scoped to a recording.

Release verification covers generated recordings up to 24 hours and saved results from the 18 approved development nights in an isolated copy. The development timings are descriptive and in-sample. Clinical, screen-reader and browser display-size acceptance remain open.
