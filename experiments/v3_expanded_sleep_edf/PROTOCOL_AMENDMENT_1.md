# Temporal V3 protocol amendment 1: candidate 4 (raw-signal CNN)

Approved by the project owner on 2026-12-16 (option "b"), after cross-validation of candidates 1–3 and
**before** the locked test was opened. Written and committed before the first CNN run; nothing below is
changed after seeing results.

## Why

Candidates 1–3 on the 13 hand-made features reached at most 79.83% out-of-fold accuracy (hgb+hmm). Per-night
normalisation of those features did not help (79.92%, exploratory). The locked test is the last clean
holdout, so one more pre-declared candidate is added before it is used.

## Candidate 4: `cnn+hmm`

- **Input:** raw EEG Fpz-Cz and EOG horizontal at 100 Hz, 30 s epochs (2 × 3000 samples), the same epochs
  as the feature pipeline (30 min wake trim, Movement and `?` dropped after context is formed). Each
  channel is standardised within its own recording (median, IQR; clipped to ±20). No labels are used.
- **Context:** the epoch and its two neighbours on each side (5 epochs, edge epochs repeated).
- **Epoch encoder:** Conv1d(2→64, k=50, s=6) → BN → ReLU → MaxPool(8) → Dropout(0.5) →
  3 × [Conv1d(→128, k=8, same padding) → BN → ReLU] → MaxPool(4) → global average → 128-d.
- **Sequence head:** 1-layer bidirectional GRU (128 per direction) over the 5 encodings; the centre output
  (256-d) → Dropout(0.5) → Linear(5).
- **Training (fixed budget, no early stopping, no search):** AdamW, lr 1e-3, weight decay 1e-3, batch 256,
  15 passes, class-balanced cross-entropy, seed 42, mixed precision on the GPU.
- **Decoding:** the same hybrid-HMM Viterbi as candidate 3 (`v3lib.decode_frame`), with transitions fitted on
  the training folds only.
- `cnn` without the HMM is reported for information only; the candidate is `cnn+hmm`.

## Evaluation (unchanged)

Same 56 development participants and the same five participant-grouped folds
(`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`). Stop rule: the first candidate, in the
order 1 → 4, with pooled out-of-fold accuracy ≥ 80% is selected. If none reaches it, the best of the four
by out-of-fold accuracy is frozen. Either way the locked test is then opened exactly once and reported
whatever the result, with kappa and per-stage results, alongside the frozen Temporal V2.
