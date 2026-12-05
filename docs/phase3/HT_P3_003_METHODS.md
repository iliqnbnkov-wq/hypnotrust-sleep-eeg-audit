# Phase III full-recording methods

## Local scheduling and recovery

Dataset Management schedules verified Sleep-EDF SC400–SC408 jobs. Each request binds the official PSG SHA-256, native EEG metadata, interval, quality and band settings, chunk size, package versions, and the frozen model artifact hashes. Jobs recheck the managed EDF before reading and before committing. A single worker for the local registry acquires an OS lock. SQLite transactions bind each non-overlapping measured block to its checkpoint. On stopping, the next worker can acquire the lock and resume safely. It can also resume canceled or failed jobs on explicit request. Successful revisions, their findings and job status are committed together, preserving review identifiers on reuse. A changed artifact or config requires a new request.

The quality and spectral calculations use native rates, fixed half-open intervals on an elapsed recording grid, and unfiltered data. Sample endpoints round to the nearest native sample index once for each grid boundary. The last incomplete signal window is recorded as unmeasured. Welch uses Hann segments of up to 4 s with 50% overlap and constant detrending within each segment. Absolute band power integrates linearly interpolated endpoints. Relative band power refers to 0.5–45 Hz, truncated at the available PSD maximum. The job computes one channel baseline across the requested interval, using all eligible windows across chunks. Deviations use the median and 1.4826×MAD, excluding windows with technical flags. A zero MAD or insufficient baseline suppresses the corresponding deviation rule. QA coverage counts examined signal windows and retains invalid-sample flags. Full coverage requires both the signal-window and frozen staging extents to reach the original recording end.

Temporal V2 uses the original full-trace context and original filtering. The adapter runs the frozen inference and optional frozen V3b transformation once for the verified source and selection. Partial staging reports only fully contained 30-second epochs on the original timeline. Whole-record filtering for this legacy adapter avoids introducing analysis block filter edges. No model or calibrator is fitted.

The registry, progress, detailed exports and raw sources stay outside Git. To restart the worker and check results from the repository root:

```powershell
$env:PYTHONPATH="$PWD;$PWD/src"
python -B -m hypnotrust.studio.full_night status
python -B -m hypnotrust.studio.full_night work
python -B -m hypnotrust.studio.full_night resume <job-id>
python -B -m hypnotrust.studio.full_night cancel <job-id>
```

Commands `resume` and `cancel` take a job ID from `status`. Use `run --record sleep-edfx:1.0.0:sleep-cassette:SC400:1 --start 0 --end 300` for one explicitly partial request, or `run` for the whole approved cohort. Job-level reported analyzed duration is the duration of examined complete windows, independent of the number of EEG channels.

## N2↔N3 exploratory study

The reference is the official companion hypnogram revision verified by SHA-256, matched by recording and 30-second epoch. Both adjacent runs must have at least k contiguous epochs for k=1, 2, 3 or 5. Unknown stages and timeline gaps break runs. Each transition is counted once per supported k and direction. Code reuse across the four sensitivity conditions avoids re-reading the same transition windows. Each 10-second window advances by 5 seconds and is centered on offsets from −55 to +55 seconds for the default ±60 second extent. Both EEG derivations are analyzed at native rates. Absolute delta integrates 0.5–4 Hz in µV². Relative delta divides that power by the 0.5–45 Hz reference when available.

The primary descriptive estimates use all valid PSD windows. A separate QA estimate requires the window to be fully covered by EEG QA with no intersecting quality flag. The local CSVs preserve the exact status of each analysis window, including assessment scope, invalid values and edge exclusions. At each offset, the recording estimate is the median across transitions. Participant estimates average available recording estimates with equal night weights. Cohort means then weight participants equally, and participant quartiles describe spread. The figures illustrate the participant quartiles for k=3 and the QA-clear k=3 sensitivity curves. The selected paired differences additionally require all five offsets in −30 to −10 and +10 to +30 s for each participant.

These are descriptive estimates from a development cohort. Overlapping windows, adjacent transitions and repeated nights within one participant are dependent. N3 scoring is related to slow-wave activity and the transitions are anchored to the reference labels. There are no significance tests or clinical interpretations. Historical E0 and E1 inputs and artifacts are maintained separately.

## Stage reliability and V4 provenance

Reliability uses the intersection of exact absolute starts with both V2 and V3b probabilities, restricted to known reference stages. V2 and V3b full-set metrics share this denominator. V3 scores only the retained epochs selected by the original per-recording confidence queue. Its realized coverage and error capture are reported on matched rows. The risk–coverage curve ranks by decreasing confidence and breaks ties by canonical recording and epoch order. The V3 point on that plot uses the original queue, which still operates per recording.

ECE is the sample-weighted absolute gap between bin accuracy and mean predicted-class probability using ten bins of width .1, with confidence 1 in the final bin. Multiclass Brier is the mean sum of squared deviations from the one-hot reference. Log loss uses the natural logarithm of the true-class probability with a floor of 1e-15. All probability metrics explicitly index in the frozen stage order. Macro F1 averages the five fixed classes, with absent precision/recall support treated as specified in the export. Outputs include confusion matrices with true classes as rows, stage metrics, and per-participant estimates. Pooling matched epochs produces the main descriptive table. The comparison is in-sample and unsuitable as independent generalization evidence.

Local history searches in the original checkout and the research branch used `git log --all -i --grep='v4\|stage.aware'` and `git ls-tree -r --name-only HEAD`. A source search in `core` and `src` found `v4_stage_aware` as a type literal in `core/types.py`, and the default policy in `core/config.py` is V3. GitHub commit searches for stage-aware and V4 review returned no matching commits. A literal or historical description is insufficient to reconstruct the policy. V4 is unavailable pending the original implementation, configuration, artifact hashes and reproducible provenance.

## Findings and offline report

The Findings workspace combines saved threshold evidence, window deviations, review-queue entries, annotated short N2↔N3 reversals, the longest annotated N3 interval and brief respiratory measurements. Signal-quality and possible artifact rules describe technical evidence. Within-recording deviations describe statistical outliers. The respiratory sample is a channel-specific median, range and valid-sample fraction from the first 30 seconds. Expert respiratory event labelling remains a separate prerequisite.

Findings carry their source revision, exact timestamps, physical measurements, thresholds, reference and human review status. Overlapping related intervals on the same recording and channel are grouped while retaining the individual events. The EEG Laboratory opens the source interval, limited to a 300-second viewport for long observations. Reports separately plot reference stages and predictions. Signal coverage is shown by method, with union duration and missing channel types. Main sections, findings and explanatory text are available in Bulgarian and English. PDF and embedded HTML figures render locally using matplotlib. HTML can fall back to tabular hypnograms when that dependency is absent. JSON and CSV supply complete evidence records.
