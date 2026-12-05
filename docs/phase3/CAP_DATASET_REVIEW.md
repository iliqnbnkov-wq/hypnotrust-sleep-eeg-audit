# Respiratory research preparation

## Official release

PhysioNet CAP Sleep Database v1.0.0 (DOI 10.13026/C2VC79) contains 108 PSG recordings from the Sleep Disorders Center in Parma. The documentation identifies 16 healthy controls and 92 recordings in diagnostic groups.

| Documented group | Recordings |
| --- | ---: |
| Healthy controls | 16 |
| Nocturnal frontal lobe epilepsy | 40 |
| REM behavior disorder | 22 |
| Periodic leg movements | 10 |
| Insomnia | 9 |
| Narcolepsy | 5 |
| Sleep-disordered breathing | 4 |
| Bruxism | 2 |

The documented montages include frontal F3/F4, central C3/C4 and occipital O1/O2 signals referenced to A1/A2, plus additional bipolar EEG derivations on some recordings. Respiratory signals include airflow, thoracic and abdominal effort, and SaO₂. EOG, submentalis and tibial EMG, and ECG are also described. The adapter will need to verify exact labels, bases, rates, units, artifacts and valid coverage per recording. [PhysioNet CAP release and documentation](https://physionet.org/content/capslpdb/1.0.0/)

The annotation inventory describes expert Rechtschaffen & Kales sleep staging and CAP phase A annotations. REMlogic text includes stage, position where available, time of day, event, duration and signal location. The corresponding WFDB annotation auxiliary strings encode the same information. The published event types do not establish expert onset, duration, subtype, or scored negative coverage for obstructive, central or mixed apneas or hypopneas. A diagnostic group records subject classification. [PhysioNet annotation documentation](https://physionet.org/content/capslpdb/1.0.0/#annotations)

## Endpoint decision

The public release documentation supports a signal-availability and signal-quality feasibility study. A supervised apnea or hypopnea event endpoint remains blocked until there is an aligned, documented and approved expert event reference with usable positive and negative coverage. Any future reference must specify scoring rules, reviewer provenance, event classes, recording time alignment, excluded signal intervals and sleep-stage alignment before endpoint analysis. The four SDB records are insufficient on their own to establish generalization. The proposed cohort manifest reserves participants by purpose and does not assign individual recordings.

The local adapter currently validates normalized synthetic annotation rows, clock rollover, known stage/CAP types, unknown annotations and respiratory endpoint prerequisites. It has no CAP downloader or dataset import action. No CAP recordings or patient-level annotations were accessed for this preparation.

## Access and attribution

PhysioNet lists open access under the Open Data Commons Attribution License v1.0. Public redistribution of the database or a derivative database requires the appropriate license notice and attribution. Public use of a produced work has a corresponding notice requirement. The licence governs database rights. Further rights in individual contents or other data-protection obligations may apply. PhysioNet also requests citation of the original Terzano et al. CAP scoring reference and the PhysioNet platform. [PhysioNet release](https://physionet.org/content/capslpdb/1.0.0/) · [ODC-By licence, section 4](https://opendatacommons.org/licenses/by/1-0/)
