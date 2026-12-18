# Protocol amendment 2 (DRAFT): label-free night window for Temporal V3

Status: **end rule fixed by the owner on 2026-12-18 21:26 UTC (option a); fixed here before any model run:
window = LightsOff to LightsOff + 9 h (clipped to the end of the record).** The 9 h value is the one put to the
owner in the question; it was not tuned on any result.

Earlier status: draft, nothing run. Written 2026-12-18 before any model run, at the owner's request
("Да давай", 2026-12-18 21:12 UTC) to plan a night window that does not use the expert hypnogram.
Frozen V3 (`a8a57def…6484`), frozen V2, `LOCKED_SPLIT.json` and the published locked-test result (75.93 %,
kappa 0.675) are unchanged.

## Why

The V3 experiment fed the model the window from 60 epochs before the first to 60 epochs after the last scored
N1–REM epoch of the **expert hypnogram**. A new recording has no hypnogram, so this window is not available in
real use. The 75.93 % holds only for that hypnogram-derived input.

## What Sleep-EDF provides (checked)

- `SC-subjects.xls` (sleep-edfx 1.0.0, SHA-256 `93d65494…6080`, matches `SHA256SUMS.txt`) has columns
  `subject, night, age, sex, LightsOff`. **There is no lights-on time.** Only `subject, night, LightsOff` were
  copied to `SC_LIGHTS_OFF.csv`; age and sex are not used.
- Descriptive comparison on the 111 development nights (56 participants; no model run;
  `scripts/v3_expanded/lights_window_compare.py` → `LIGHTS_WINDOW_DEVELOPMENT.json`):
  - lights-off minus the experiment window start: median +25.5 min (5th–95th percentile −7 to +394 min);
  - in 28 nights the hypnogram scores sleep more than 60 min **before** lights-off (daytime sleep in the
    ~20 h cassette recordings), so the experiment window there includes daytime sleep a lights window excludes;
  - in 11 nights lights-off is earlier than the experiment window start (sleep latency over 30 min).
  The two windows therefore differ materially; the published figure cannot be assumed to carry over.

## Proposed method (to approve)

1. Window start: `LightsOff` from `SC_LIGHTS_OFF.csv`.
2. Window end: **open question for the owner** (Sleep-EDF has no lights-on). Options:
   - (a) fixed time in bed after lights-off (e.g. 9 h), chosen before any run;
   - (b) a signal-only end-of-night detector, specified and frozen before any run;
   - (c) a lights-on proxy from the event-marker channel. A first look at 8 development nights (SC400–SC403)
     found a continuously varying 1 Hz signal with hundreds of jumps per night and no discrete code at either
     lights-off or the end of the night, so (c) is not supported without further documentation.
3. Temporal context rebuilt inside the window; epochs without a scored stage are excluded from scoring only
   (not from the model input), so the input never depends on the hypnogram.
4. Evaluation: subject-wise 5-fold CV on the 56 development participants with the frozen V3 recipe refitted per
   fold (analysis models only, never saved as a release), comparing the experiment window and the lights window
   on the same folds. Metrics: accuracy, Cohen's kappa, macro-F1, with participant bootstrap CIs.
5. Not used: the locked test (spent; never re-evaluated) and the secondary set (no tuning; a one-time check
   would need a separate owner decision).
6. Labels in the Workstation stay "not validated" until this evaluation is done and reported.

## Workstation (implemented, research mode)

The Sleep Architecture page offers, for V3 only, "Lights-off to lights-on · not validated" next to the default
"Experiment crop (expert hypnogram) · tested". The user enters lights-off and lights-on clock times; the recording
start comes from the EDF header. Provenance records `v3_input.mode = "lights_window"`, the times, the window and
`validated: false`.

## Result (development CV, run once on 2026-12-18 after the rule was fixed)

`scripts/v3_expanded/cv_lights_window.py ... 9` → `CV_LIGHTS_9H.json`. Same five folds as the original V3 CV;
fold models refitted with the frozen recipe on training participants' experiment windows; not saved.

| Window given to the model | Scored epochs | Accuracy [95% CI] | Kappa [95% CI] | Macro-F1 |
|---|---|---|---|---|
| Experiment crop (expert hypnogram) | 146,980 | 0.7983 [0.777–0.818] | 0.722 [0.695–0.748] | 0.731 |
| Lights-off + 9 h (no hypnogram) | 119,502 | 0.7760 [0.752–0.798] | 0.696 [0.665–0.725] | 0.727 |

- The experiment arm reproduces the original CV exactly (0.79829, kappa 0.7221), so the pipeline is unchanged.
- The lights window is 2.2 points lower in accuracy. Per-stage F1 for N1–REM is similar (lights vs hypnogram crop: N1 0.456 vs 0.454,
  N2 0.825 vs 0.819, N3 0.678 vs 0.676, REM 0.804 vs 0.794); the difference comes mainly from Wake
  (F1 0.873 vs 0.914), with about 23,000 fewer easy wake epochs and different epochs scored in each window.
- This is a development-CV estimate (participants never in their own fold's training), not a locked-test result.
  The locked test was not used. The secondary set was not used.
