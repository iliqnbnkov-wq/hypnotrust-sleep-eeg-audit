# Handoff to the auditor

Review [Draft PR #10](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/10) against release/hypnotrust-research-v1.0 at `219929ec16d50331c13ff30e2043043fb6d6e5b6`. The tested implementation ends at `4962870ed165d387ccc398986d430a69c499a07a`. The succeeding handoff-only revision adds the five CP5 documents. Independent acceptance is pending.

1. Use the [remediation matrix](REMEDIATION_MATRIX.md) to trace each finding to its behavior and remaining evidence gap. The [execution record](EXECUTION_STATUS.md) contains the chronological checkpoint history.
2. Reproduce the [focused tests](TEST_EVIDENCE.md) in an authorized synthetic-only workspace. Compare skip reasons and counts separately from passes. Compare the private trace checksum if the owner supplies the trace.
3. Review the distinct artifact roles and pins against coordinator response REV-HT-SCI-002-F009-001-R1. The reference is the RC.1 manifest blob recorded in CP3, field canonical_git_blob_sha256. The implementation used the three supplied values without opening frozen artifacts.
4. For any later hosted verification, obtain approval for a synthetic-only Windows and Ubuntu path that materializes only reviewed code, dependencies and generated inputs. The current workflow includes frozen files. Record both the tested commit and any PR merge-result SHA with job IDs.
5. Evaluate historical fitting evidence, real-fixture outcomes, full bilingual UI and PDF behavior separately under the appropriate authorization. The [scientific limitations](SCIENTIFIC_LIMITATIONS.md) describe what the current evidence supports.
