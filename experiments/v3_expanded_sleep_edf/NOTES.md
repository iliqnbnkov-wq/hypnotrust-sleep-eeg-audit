# Temporal V3 overnight notes (2026-12-16 → 17)

## Open questions for Iliqn

None so far.

## Decisions taken and why

- **SC409 in development.** The project owner released it on 2026-12-16 ("освободи го"), as the approved
  protocol says. The CLAUDE.md rule "subject 9 holdout only" still holds for V1/V2 work.
- **Feature code.** V3 reuses `core/feature_extraction.py` (the extractor the app uses for V2 inference).
  `configs/baseline_v1.yaml` describes slightly different filters and EOG bands, but no code in the repo
  implements it, so the code path that exists is the reproducible one. V2 is compared on the same features.
- **Locked split hash.** `LOCKED_SPLIT.json` is hashed with LF line endings; on this Windows checkout git
  writes CRLF, and the LF-normalized SHA-256 matches the hash recorded at lock time.
- **Download route.** physionet.org redirects to `physionet-open.s3.amazonaws.com`; single streams ran at
  ~0.3 MB/s, so 8 parallel curl streams with resume. Every file is checked against the SHA-1 in the split.
- **Dry run.** A pipeline check on 27 development participants (dev-only, flagged `dry_run`, never used
  for selection; freezing refuses dry-run reports). RF 79.98%, HGB 81.0% out-of-fold.
- **Python env.** Installed scikit-learn is 1.8.0 while requirements.txt pins 1.9.0. Not changed overnight;
  the version is recorded in every report.

## Data and outputs (outside the repo)

- Raw EDF: `C:\Users\User\hypnotrust-data\sleep-cassette`
- Features: `C:\Users\User\hypnotrust-data\features_v3`
- CV: `C:\Users\User\hypnotrust-data\cv_v3`; frozen model and test: `C:\Users\User\hypnotrust-data\final_v3`

## Log

- d21d5c2 scripts + isolation tests (4/4 pass); 00b457e report generator.
