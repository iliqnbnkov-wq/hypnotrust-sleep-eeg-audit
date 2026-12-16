# Temporal V3 expanded-cohort protocol (locked before any feature extraction)

Approved by the project owner on 2026-12-16. Full text: https://claude.ai/artifact/9RezFq7MYuv62jPbd3eHmq

- `LOCKED_SPLIT.json` fixes participant roles. SHA-256 of the file at lock time:
  `00cf05a076e4f4999d1445ce55a0a20a0dc71346106216b423de6ee2d0590c7a`.
- Locked test: 12 of 58 cassette participants SC420–SC482, drawn with seed 20261216.
  It is evaluated exactly once, after the final model is frozen by SHA-256, and reported whatever the result.
- Secondary external: SC410–SC419 (already seen once by V5d; reported separately, never used for decisions).
- Development: all other participants, including SC400–SC409. Model and calibrator selection use
  participant-grouped cross-validation inside this set only. Both nights of a participant share one role.
- Temporal V2 and calibrator V3b stay frozen and are evaluated on the same locked test as the baseline.
- Primary endpoints: accuracy and Cohen's kappa with 95% participant-level bootstrap intervals.
  Success criterion: accuracy point estimate >= 80%, reported with its interval and kappa.
- Public data only. Research result, not clinical validation.
