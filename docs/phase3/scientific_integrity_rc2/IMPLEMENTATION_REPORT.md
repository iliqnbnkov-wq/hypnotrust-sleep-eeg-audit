# HT-SCI-002 implementation report

The implementation under review is `4962870ed165d387ccc398986d430a69c499a07a` on Draft PR #10. Its baseline is RC.1 `219929ec16d50331c13ff30e2043043fb6d6e5b6`. The subsequent CP5 commit contains only the five handoff documents. [Draft PR](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/10)

| Checkpoint | Published revision | Outcome |
|---|---|---|
| CP0 | 2b92ecd | Registered the baseline and scope. |
| CP1 | 26e8331, eba6db5 | Separated model and calibrator membership, grouped reliability metrics by exposure, and carried requested and measured coverage into workstation views and reports. |
| CP2 | 7e1a882 | Corrected skip and assertion behavior. Development import verifies catalog identity and digest before parsing. |
| CP3 | a7c72c6, 0adec62 | Enforced ordered feature identity and bound model, calibrator and schema reads to coordinator-approved RC.1 digest values. |
| CP4 | 4962870 | Exercised synthetic coverage, import, inference, bilingual JSON export, snapshot identity and archive recovery. Hosted CI and the full graphical workflow remain unverified. |
| CP5 | Handoff-only commit containing this document | Prepared the evidence and outstanding questions for an independent reviewer. |

The four focused suites passed 13 tests. Three real-recording checks reported missing-fixture skips. Frozen artifacts, scientific thresholds and fitting procedures were outside the change set. The audit and reproduction scripts cited in the original assignment were unavailable. [Test evidence](TEST_EVIDENCE.md) · [Finding-by-finding matrix](REMEDIATION_MATRIX.md)
