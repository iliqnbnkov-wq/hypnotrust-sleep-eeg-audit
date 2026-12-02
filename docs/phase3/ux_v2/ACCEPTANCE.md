# HT-P3-006B-R1 workstation acceptance

The workstation starts from `app/studio_ux.py`. The top bar retains recording identity and context across modes. Research, Signal, Review and Report each remember the last page opened in that mode for the browser session. Focus mode gives the current workspace the full width and collapses the Signal toolbar while keeping the recording bar, timeline and inspector available.

## Time and measurement

- The active window is shared by the signal tracks, their stage and event overlays, the full-recording hypnogram highlight and the live respiratory view. Window presets, start and epoch navigation, and event jumps respect recording boundaries. The timestamp field and overview slider update the same window. Plot axes remain linked while these controls operate.
- A and B select zero-based original sample numbers for the chosen channel. The display interval is half-open `[start, end)`. The measurement interval includes both cursor samples. Time and amplitude differences use B minus A. RMS and peak-to-peak use the samples between the endpoints in either order. The sample rate provides the time difference directly. Each channel accepts an independent symmetric display limit in its physical unit.
- The display envelope can reduce chart points. Cursor results use the original samples even when filtered traces are displayed. One sample is valid for both cursors. The inspector reports an unavailable measurement when the selected interval contains nonfinite samples.

## Module interfaces

- `ReviewSource` presents recording-level findings, events overlapping a bounded interval and review submission by event ID. `RegistryReview` delegates to the existing registry and findings implementation. `event_evidence` maps stored events into the workspace inspector with recording and channel identity.
- `RespiratorySource` returns signals, expert annotations, experimental candidates and technical intervals with explicit provenance. The implemented provider is the deterministic synthetic fixture. Live respiratory signals follow the active recording window. The approved respiratory analysis provider can be integrated behind the interface once available.

## Verification

Run the UX suite from the checkout with `python -m pytest tests/studio/ux -q`. The standard test environment puts its temporary registry outside Git. During this acceptance run, test-local setup allowed only the isolated synthetic registry inside `ht006b` to honor the workspace restriction. The application's registry rules remain in force.

The UX suite passed 10 tests. Pytest reported one dependency deprecation warning from anyio.

Coverage includes a known cosine, a fractional window over an analytic EDF, the final sample boundary, single and reversed cursors, raw-versus-overlay equivalence, channel scales, synchronized event and epoch jumps, respiratory time alignment, mode persistence, and localization. Browser evidence covers the English light theme at [1920×1080](screenshots/signal-en-light-1920x1080.png) and the Bulgarian dark focus view at [1366×768](screenshots/signal-bg-dark-focus-1366x768.png). The acceptance run used synthetic recordings. Separate screen-reader and real-recording performance audits remain open.
