# HT-P3-007 verification

## Automated

The Studio CI test selection completed with **161 passed, 10 subtests passed, and 5 warnings**. AnyIO emitted a Pytest deprecation warning. The four other warnings came from the existing scikit-learn metric tests reporting label ordering. The test registry and all auxiliary outputs were isolated under the Workstation checkout and contained synthetic data.

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
python -m pytest -q -rs -p no:cacheprovider tests/studio tests/test_temporal.py tests/test_validation.py tests/test_uncertainty.py tests/test_edf_evaluation.py
```

With a test directory inside the checkout, the test harness scoped the temporary registry exception to that directory. The standard test command uses its normal temporary directory outside the checkout. The production registry keeps its Git-directory guard.

The unified workflow test covers selection of a synthetic recording, the native sample cursor measurements, separate reference and prediction roles, a group window round trip, 31 unique seconds across two overlapping groups, rejection of a stale decision, append-only decision history, scope isolation between recordings, and rejection of an outdated report selection. It also checks saved-prediction provenance in the report, and HTML, PDF and CSV output. No protected evaluation files were opened. Frozen analysis methods and model artifacts were retained.

## Live Chrome

A fresh synthetic registry held two deterministic EDF recordings and seeded reference, prediction and review evidence. The browser switched recordings and selected the primary EEG before inspection.

- [1920×1080, English light](screenshots/synthetic-lab-1920x1080.png). The EEG, reference stages and saved predictions used the same 30–35 s window. Moving cursor B with the keyboard produced Δt 4.98 s, peak-to-peak 0 µV and RMS 0.0105287251086439 µV.
- [1366×768, Bulgarian dark focus](screenshots/synthetic-review-bg-1366x768.png). The selected group survived the signal and report round trips and the language and focus changes. The specialist history showed the persisted decision. The viewport had no horizontal overflow or browser runtime errors.
- The one-minute review budget selected two overlapping groups covering 31.0 unique seconds. Chrome downloaded JSON, CSV, HTML and PDF. The JSON contained the persisted specialist decision and only the selected groups and their original evidence. CSV included the synthetic dataset and decision notes, HTML identified the selected-group scope, and the PDF download had a valid PDF signature.
