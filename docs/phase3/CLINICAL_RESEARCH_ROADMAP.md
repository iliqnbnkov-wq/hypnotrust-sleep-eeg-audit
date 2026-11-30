# Clinical research roadmap

## Respiratory measurements

Studio inventories airflow, thoracic and abdominal effort, other respiratory channels, SpO2 and heart rate when the recording supplies them. The respiratory view shows selected signals and the available annotated or model-predicted stages in the same elapsed interval. The SpO2 summary uses explicit percentage units.

A future event detector depends on approved synchronized PSG, documented sensors and signal coverage, expert respiratory event annotations and a quality-assured sleep denominator. Build an event-level reference protocol, preserve participant-level development and validation splits, and quantify uncertainty, missed events and false alarms before publishing detector metrics. AHI requires a validated event definition and a known valid sleep denominator.

## Cognitive and electrophysiological research

The current EEG feature table provides relative delta, theta and alpha power, alpha peak, spectral slowing ratio, entropy, Hjorth complexity and optional same-grid coherence. Future studies need a prespecified hypothesis, montage and reference harmonization, documented preprocessing, participant-level validation and confounder handling. Candidate features should be compared to an independently curated reference cohort with known data quality.

## Extensions

Epileptiform activity, sleep fragmentation, REM-associated abnormalities and neurodegenerative research require their own labelled cohorts and endpoint definitions. Dataset additions can implement a profile with channel mappings, provenance and access rules. The event and report schemas can hold traceable experimental results while retaining source, interval, confidence and human review. CAP and SHHS adapters remain planned. Data acquisition and classifier training are separate future research activities.
