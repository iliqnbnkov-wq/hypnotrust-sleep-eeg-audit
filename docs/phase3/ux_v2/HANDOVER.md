# HT-P3-006B checkpoint handover

This is the historical standalone UX checkpoint. For the integrated Workstation, start with the [integration notes](../unified_workstation/INTEGRATION.md) and [release verification](../unified_workstation/RELEASE_VERIFICATION.md).

Baseline 376d923 and implementation ac913cc. The isolated branch contains the baseline audit, the inspector in page_lab.py, translated controls in i18n.py, measurement.py and test_measurement.py.

The signal inspector uses the original selected channel window. A and B are indices into that window. Both endpoint samples contribute to peak, peak-to-peak and RMS. Time is recording-relative seconds; elapsed duration is t[B] minus t[A]. Amplitudes retain the SignalWindow physical unit. Nonfinite samples invalidate the interval. No frequency estimate is inferred. The selection shades the waveform.

Synthetic tests: 5 passed on baseline, 7 passed on implementation (25.81 seconds, exit 0, one anyio deprecation warning). The analytical test uses a 12-unit, 10 Hz cosine sampled at 40 Hz. Expected RMS 12/sqrt(2), peak-to-peak 24, signed change -12, elapsed time 0.175 seconds. Single sample and missing sample tested.

At this checkpoint, Streamlit reported startup on port 8874, the loopback health probe timed out and the Chrome crash handler failed to start. UI coverage then came from Streamlit AppTest. The unified Workstation later connected the review backend and synchronized Lab, hypnogram and findings navigation. Release verification covers both entry points and uses approved development recordings for the saved-results performance check. Browser display-size and accessibility acceptance remain open.
