# Temporal V3 overnight notes (2026-12-16 → 17)

## Final result (2026-12-17, locked test opened once)

- Candidate 4 cnn+hmm: 79.02% OOF (kappa 0.717). No candidate reached 80%; the stop rule kept the already
  frozen hgb+hmm (79.83% OOF). Not refitted.
- **Locked test (12 new participants, 27,221 epochs): Temporal V3 75.93% [71.5, 80.1], kappa 0.675, N1 F1 0.462.**
  Frozen Temporal V2 on the same epochs: 59.33% [51.1, 66.1], kappa 0.454, N1 F1 0.292.
- Secondary external (10 participants): V3 83.37% [80.8, 86.0], kappa 0.771; V2 79.02%, kappa 0.710.
- The >80% goal on the locked test is **not met**. Per protocol nothing is retuned on the test set. The test
  set has a larger N1 share (14% vs 11% in development), which is where every model is weakest.
- Files: `TEMPORAL_V3_REPORT_BG.md`, `results_locked_test/` (JSON copies), `LOCKED_TEST_EVALUATED.json` marker.

## Earlier state (paused 2026-12-16 ~23:35 Sofia, at the owner's request)

- Owner chose **(b)**. Amendment 1 is committed before any run (`PROTOCOL_AMENDMENT_1.md`, f9464a2); scripts
  in 8da0261. Both pushed to `claude/project-thread-6ol6e3`.
- PyTorch 2.6.0+cu124 is installed in `C:\Users\User\ht-v3-venv` (system site-packages visible); GPU works.
- Raw development epochs: `hypnotrust-data\raw_v3\raw_development.npz` (sha256 78a14d7f…, 146,980 kept epochs,
  aligned 1:1 with the feature table).
- All downloads are complete and verified: development 222/222, locked_test 46/46, secondary 38/38.
- CNN CV was **stopped deliberately** during fold 2 (pass 7/15). No result was read or used. Its partial log
  is `cv_v3\cnn_train_aborted_20261216.log`; `cnn_fold1.pt` will be overwritten by the rerun.
- Locked test is still **not** opened.

**Next step (≈70 min on the GPU):**

```powershell
cd C:\Users\User\ht-v3-worktree; C:\Users\User\ht-v3-venv\Scripts\python.exe -P -E scripts\v3_expanded\cross_validate_cnn.py C:\Users\User\hypnotrust-data\features_v3 C:\Users\User\hypnotrust-data\raw_v3 C:\Users\User\hypnotrust-data\cv_v3
```

Then `freeze_and_evaluate.py freeze … <raw_dir>` per `selection.json`, extract the locked-test and secondary
features/raw epochs with `--final-test`, and run `evaluate` once.

## Open questions for Iliqn

**1. (Answered: option b.) No candidate reached 80% in cross-validation. How do we proceed before the locked test is opened?**

Official CV, 56 development participants, 146,980 epochs (commit 2770582, `cv_v3/cv_report.json`):

| Candidate | Accuracy [95% CI] | Kappa | N1 F1 |
|---|---|---|---|
| rf (V2 recipe) | 76.77% [74.4, 79.1] | 0.684 | 0.436 |
| hgb | 78.44% [76.3, 80.4] | 0.706 | 0.469 |
| hgb+hmm | **79.83%** [77.7, 81.8] | **0.722** | 0.454 |

The protocol says "stop at the first candidate that reaches 80%"; it does not say what to do when none
does. The locked test is one-shot, so opening it is not reversible. I have **not** opened it.

- (a) Freeze hgb+hmm as is (already frozen, see below) and run the one-shot test now; report honestly.
- (b) Amend the protocol with one more pre-declared candidate, tested on development CV only, then open
  the test once. The exploratory per-recording normalisation result below shows whether that is worth it.

Exploratory check (development only, not in protocol, commit 54e5cae): standardising every feature within
its own night gives hgb+hmm 79.92% (kappa 0.722), i.e. no real gain. The ceiling is the 13 hand-made
features, not the classifier. Published raw-signal CNNs on this cassette set report ~82–85%.

**Recommendation: (b) with a raw-signal CNN**, because opening the test now spends the last clean
holdout; if a CNN is tried later there would be no untouched test left. Concretely: amend the protocol
with one pre-declared small CNN on Fpz-Cz (+ EOG) 30 s epochs, same folds, same stop rule, then open the
test once with whichever model wins CV. This needs PyTorch (not installed; this PC has an RTX 3050,
~2.5 GB download), so I need your OK for the protocol change **and** the install.
If you prefer (a), run: `python -P -E scripts\v3_expanded\extract_features.py <data> <features> --role locked_test --final-test`,
the same for `secondary_external`, then `freeze_and_evaluate.py evaluate <features> <final_v3>`.

Frozen now (reversible, nothing evaluated): hgb+hmm, SHA-256
`a8a57def990f7a2abbd4dc6f41ca73fd04c0f569b89d190514b1416343796484`, `C:\Users\User\hypnotrust-data\final_v3`.

### Draft protocol amendment for option (b), for approval

> Candidate 4 (added 2026-12-17, before the locked test is opened): a small 1-D CNN on raw 30 s epochs of
> EEG Fpz-Cz and EOG horizontal (100 Hz), with ±2 epochs of context and the same hybrid-HMM decoding.
> Same development participants, same 5 participant-grouped folds (seed 42), same stop rule (first
> candidate with out-of-fold accuracy ≥ 80%). Fixed architecture and training budget declared before
> the first run; no search. If it does not reach 80% either, the best of the four is frozen and the
> locked test is opened once, reported whatever the result.

## Stage 4 (separate branch, same night)

Worktree `C:\Users\User\ht-stage4-worktree`, branch `claude/stage4-workstation-demo` from
`integration/research-v1.1-base` (e53020e). Scripted demo, test and measured times: see
`docs/DEMO_WORKSTATION_BG.md` there. Template-cache experiment parked on `claude/stage4-plot-template-cache`.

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
- Official extraction: 56 participants, 111 recordings, 146,980 epochs (W 53,605 / N1 16,495 / N2 49,816 /
  N3 8,704 / REM 18,360), features SHA-256 cc048d8b…987c2e.
- CV run 1 (commit 4b6bf33): hgb+hmm 73.86%. Cause: HMM divided balanced-weight probabilities by the
  empirical prior a second time. Fixed in 2770582 (a bug fix inside the same candidate, not a new one);
  run 1 kept as `cv_v3/cv_report_run1_hmm_double_prior.json`. CV run 2 numbers are in the table above.
- Full test suite after these steps: 163 passed / 3 skipped (core) and 205 passed (studio).
