# Model Card Summary

## Intended use

Educational and research demonstration of uncertainty-aware review prioritization for sleep-stage predictions.

## Not intended use

Clinical diagnosis, real medical deployment, replacement of sleep specialists or automated final scoring.

## Key risks

- subject-specific variability
- N2-attractor behavior
- reduced reliability around difficult transitions
- possible mismatch between confidence and correctness

## Recommended interpretation

Use the dashboard as an audit and review-prioritization tool, not as a clinical decision system.

## Temporal V3

The current research model has its own card in Bulgarian: [MODEL_CARD_TEMPORAL_V3_BG.md](MODEL_CARD_TEMPORAL_V3_BG.md).
It states the tested conditions (Sleep-EDF sleep-cassette, healthy participants, Fpz-Cz, Pz-Oz and horizontal EOG
at 100 Hz, Rechtschaffen and Kales scoring by one scorer, night window cut from the expert hypnogram) and the
locked-test result (75.93%, kappa 0.675, 12 participants).
