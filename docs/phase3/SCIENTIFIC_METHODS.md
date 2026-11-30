# HypnoTrust Research Studio scientific methods

## Recording and time conventions

Each supported continuous EDF or EDF+ channel is read at its native sampling rate. Sample intervals are half-open in elapsed recording seconds. Endpoints are rounded to the nearest sample, with ties to even. The waveform reports sample indices and timestamps. EDF digital values are converted through the declared physical range. Electrical channels with recognised V, mV, µV or nV units are displayed and analysed in µV. Other channels retain their native units. Unknown voltage units prevent EEG spectral measurements with µV units.

An embedded EDF+ stage label is assigned by the midpoint of each complete 30-second epoch. Inconsistent labels and unscored epochs are Unknown. Separate EDF+ hypnograms require user confirmation of the pairing, matched start date and time including subsecond offset, and scored intervals aligned to the 30-second grid inside the PSG. Unscored trailing annotations are allowed. The attached revision takes precedence in the annotated view while predictions remain a distinct source.

## Spectrum and filters

| Default band | Frequency interval (Hz) |
| --- | --- |
| Delta | 0.5–4 |
| Theta | 4–8 |
| Alpha | 8–13 |
| Beta | 13–30 |
| Gamma | 30–45 |

- FFT reports a one-sided amplitude spectrum after constant detrending and a periodic Hann taper. The magnitude is divided by the taper sum. Positive interior bins are doubled. DC and an existing Nyquist bin retain their original scale.
- Welch uses constant detrending, a periodic Hann taper, up to 4 seconds per segment and 50% overlap. One-sided density is expressed in µV²/Hz for EEG. The spectrogram uses up to 2-second Hann segments with 50% overlap. Colour is 10 log₁₀ of density relative to 1 µV²/Hz.
- Band power is the trapezoidal integral of the PSD in µV², with linear interpolation at band edges. Out-of-range bands are unavailable. Relative power divides by the integrated 0.5–min(45, highest available PSD frequency) Hz power when that quantity is positive and contains the requested band. This reference is shown in the measurements. Cohort relative powers require a common reference.
- Dominant frequency is the largest positive PSD bin in that reference. Spectral entropy is Shannon entropy of the normalized densities in the reference divided by the log of the number of bins. Zero power yields an unavailable entropy and dominant frequency. RMS is the square root of the mean square and standard deviation uses the population divisor.
- Exploratory filters use an optional fourth-order Butterworth band-pass in second-order sections and a notch with Q=30, applied forward and backward to the selected window. Both assume finite samples and cutoff frequencies strictly below Nyquist. Short windows and out-of-range cutoffs are rejected. Edge transients may affect estimates. Filtering leaves the stored EDF and staging pipeline untouched.

## Sleep stages and transitions

The adapter uses the existing Temporal v2 Random Forest feature order, probability-to-stage mapping and v3 review queue. Compatible Fpz-Cz, Pz-Oz and horizontal EOG channels must have voltage units and the same sampling rate above 60 Hz. The V3b artifact optionally calibrates probabilities using the existing calibration function before the v3 queue is built. Confidence is the largest class probability. Entropy is normalized by the log of the class count. The v3 queue selects ceil(fraction × epoch count) lowest-confidence epochs.

Stage percentages divide each stage's count by known complete 30-second epochs, including Wake. Unknown duration is shown separately. Matrix cells count adjacent known epochs 30 seconds apart, including self-transitions. The transition rate counts only stage changes per hour of known epochs. Elapsed recording time alone cannot establish time in bed.

For the exploratory delta analysis, a N2↔N3 boundary requires at least k contiguous epochs on each side including the epochs next to the boundary. Only complete intervals within the recording are used. Delta power (0.5–4 Hz) is measured in successive 10-second outer windows spaced 5 seconds apart, using Welch as above. Windows are ordered by their centre relative to the boundary. The app averages each time point and direction within each recording, then averages recordings within each participant. Reported counts and curves are descriptive. Windows and events from a participant are correlated.

## Signal quality and robust deviations

Scans use full contiguous nonoverlapping windows, with 5 seconds as the default. The scan records the checked interval, channel, threshold, measurement and event time. The voltage-dependent tests below apply to channels with recognised electrical units.

| Heuristic | Default threshold |
| --- | --- |
| Invalid samples | Nonfinite fraction greater than zero |
| Flatline | Range ≤0.4 µV |
| Clipping candidate | Over 4% near either EDF limit, within one 16-bit step of that limit |
| Extreme amplitude | Peak absolute amplitude above 500 µV |
| Abrupt sample difference | Maximum finite consecutive difference above 150 µV |
| High-frequency component | PSD fraction above 0.55 in 25–min(45, PSD maximum) Hz relative to the 0.5 Hz reference, when the upper bound is at least 35 Hz |
| Mains candidate | Fraction above 0.22 in ±1 Hz around 50 or 60 Hz, relative to 0.5–min(line + 5, PSD maximum) Hz |
| Unusual local variance | Above 12 times the channel median window variance, given at least ten usable windows |

Deviation scans compare RMS, relative delta power, spectral entropy and variance against the channel median. They use `z = (value − median) / (1.4826 × MAD)` and flag absolute z above the configurable threshold, default 3.5. Technical flags are excluded from baseline fitting and deviation detection. Each baseline needs at least ten eligible windows and nonzero MAD. Optional conditioning requires an epoch of the requested stage covering the entire window and applies the chosen confidence threshold to predicted labels. Review status and notes come from researchers. Detector values and human reviews are saved separately.

## Descriptive clinical research features

For explicitly percentage-valued SpO2, Studio reports median, minimum and the fraction below 90 among finite samples in [0, 100]. EEG feature tables show relative delta, theta and alpha power, alpha peak, (delta + theta)/(alpha + beta), spectral entropy and Hjorth complexity. Optional magnitude-squared coherence uses same-grid, same-rate channels, Hann segments of 2 seconds and 50% overlap, with at least 8 seconds of usable signal. These are exploratory measurements. No respiratory event detector, AHI or disease probability is implemented.
