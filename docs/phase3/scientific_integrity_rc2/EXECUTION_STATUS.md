# HT-SCI-002 execution status

Updated 7 December 2026. Agent Nexus, Lead Implementation Engineer.

## Execution registration

- Repository `iliqnbnkov-wq/hypnotrust-sleep-eeg-audit`.
- Required execution environment is Codex Cloud. Preflight and this documentation-only registration used the local Windows Codex chat and GitHub. No Cloud executor is attached to this chat.
- Immutable baseline `219929ec16d50331c13ff30e2043043fb6d6e5b6`.
- Source `release/hypnotrust-research-v1.0`. GitHub confirmed it matches the baseline exactly.
- Authorized target `feature/scientific-integrity-rc2`. Preflight found no matching remote branch, associated PR or commits, or recoverable implementation in the checked local repositories and Cloud task listing. The older `feature/scientific-audit-remediation` branch is an ancestor of the baseline.
- The original assignment was recovered from the project coordinator’s chat. The original HT-P3-AUD-001 audit, HT-SCI-001 Task A reconciliation evidence, and reproduction scripts were unavailable in the sources checked.

## Scope and progress

| Checkpoint | Scope | Status |
| --- | --- | --- |
| CP0 | Verify the baseline and register execution on the authorized feature branch. | Preflight complete. This commit registers CP0. The GitHub connector rejected branch creation with HTTP 403, so native Git was used for publication. |
| CP1 | F001 recording-level model training and calibrator fitting provenance, evaluation strata, and explicit unknowns. F002 per-analysis requested and measured intervals, analyzed duration, coverage fraction, and status. | Pending. |
| CP2 | F004 genuine skips and meaningful assertions. F008 canonical identifiers, protected alias rejection, trusted digest checks, and disclosure of renamed-recording limits. | Pending. |
| CP3 | F009 verify the release manifest’s trusted SHA-256 digests before deserialization and record report provenance. F011 enforce the exact ordered 65-feature schema and preserve valid synthetic inference. | Pending. |
| CP4 | Run focused and authorized full regression tests, verify Windows and Ubuntu CI, exercise English and Bulgarian interfaces, verify report snapshots and archives, document unresolved scientific limitations, and confirm frozen artifact identity. | Pending. |
| CP5 | Publish the implementation report, remediation matrix, test evidence, scientific limitations, and auditor handoff. Verify the remote SHA and open a Draft PR into the release branch. | Pending. |

## Intended test strategy

Review test dependencies before execution and exclude tests that would access protected recordings, historical protected results, or mixed-subject files containing protected rows. Use synthetic data for new execution and tests. Verify both positive and negative paths for each finding. Include overlapping and partial coverage, unknown provenance, protected aliases, digest mismatches, and schema order, membership, and count. Capture passed, skipped, failed, deselected, and warning counts separately. Verify bilingual workflows, frozen artifact digests, and existing report snapshot and archive verification on the authorized revision. Preserve scientific methods and thresholds.

## Next incomplete checkpoint

CP1 (F001 and F002). Resume in Codex Cloud with GitHub write access from the CP0 commit on the authorized feature branch. Update this status with actual results after each checkpoint. No implementation or test execution has begun.

## CP1 implementation in progress

Cloud verified the CP0 remote ref and found no matching PR. A blob-filtered sparse checkout supplied the approved application modules. This increment adds separate evidence-based training and calibration strata and leaves historical membership unknown. Quality and full-night spectral writers persist measured channel support. Staging uses the union of measured epochs. The workstation and report use elapsed interval unions, with requested bounds kept separate. A 300-second measurement in an eight-hour recording displays as 1.04%.

Verification command: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python tests/studio/test_scientific_integrity_rc2_cp1.py -v`. Four synthetic tests passed, zero skips and zero failures. An isolated in-memory SQLite check executed the registry progress method with duplicated and disjoint epochs. A bilingual check rendered coverage rows with both application vocabularies. All selected Python modules compiled. No application runtime, real fixtures, CI or historical results were executed.

CP1 remains partial. The existing reliability aggregate has unknown fitting membership; no recording-level historical performance was reconstructed. The interactive spectral producer and reliability producer require safe source review. Reporting cannot establish measurement from settings alone. End-to-end bilingual workflows and immutable archive verification remain pending. Next: integrate the approved reliability and spectral producers and verify synthetic performance grouping. CP2–CP5 remain pending.

### CP1 reliability and spectral continuation

The preceding local increment is `26e83310d37216ba0d24145fd4cd3340a99c8fa1`. Its original standalone patch has SHA-256 `45a7612a2a682b511d5a53490d2ee524a564f7b97c276be9c0c6b24f7a9673ab`. GitHub still reports CP0. Publication is on hold.

Both interactive spectrum producers already save sample-derived bounds per channel. The shared coverage calculation now consumes those bounds, including existing snapshots, independently of requested settings. Reliability groups matched epochs before calculating the existing metrics, by model variant, training exposure, and applicable calibration exposure. The workstation labels pooled results and keeps legacy summaries explicitly unknown. Historical attestations remain unavailable.

`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python tests/studio/test_scientific_integrity_rc2_cp1.py -v`: six synthetic tests passed, zero skipped, zero failed. An additional isolated check exercised the production reliability orchestration with synthetic inputs and stubbed metric and storage functions: two recordings, three variants, six distinct groups, two pooled observations per variant. No model or dataset was loaded. Selected source syntax and Git whitespace checks passed. Report and live bilingual workflow verification still belong to CP4. Original audit reproduction and historical membership remain unverified. Next: CP2 review of authorized fixture-dependent tests and identifier validation.

### CP2 local implementation

Parent CP1 commit: `eba6db5d2020133e0c30cbd5e3bfc745a5880315`. The three named integration tests now report missing fixture pairs through SkipTest. Alignment is discoverable, and numerical and transition failures raise assertions. Original tolerance and reference values are unchanged. Each script was copied to an empty temporary project with no fixtures or dependencies and executed using `python -I <copied-script>`. Result: three real skips, zero passes, zero failures. The measured real-recording outcomes remain unverified.

Scope checks normalize identifiers before checking reserved subject and recording forms. Manual Sleep-EDF recording and annotation imports require matching catalog identity and digest before parsing. For unrestricted local imports, a renamed recording cannot be identified from its name alone; a trusted, authorized fingerprint catalog would be needed to determine identity. No such historical catalog was opened.

`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python tests/studio/test_scientific_integrity_rc2_cp2.py -v`: three passed, zero skipped or failed. Checks use generated bytes, an in-memory catalog and parser-boundary spies. Two earlier runs of the test harness reported two passes and one error because the temporary directory is inside a Git worktree. The final validation test isolates storage and checks the production parser handoff directly. No real EDF, model, patient record or protected fixture was opened. Next: safe CP3 ordered-feature review. Artifact digest verification requires clearance of the RC.1 digest source.

### CP3 partial: ordered Temporal V2 schema

CP2 local commit: `7e1a8821bc94a761c76dfa6d070e68ed93c4ee94`. Feature metadata, configured features, inference frames, and available model feature names/counts are checked against the source-defined ordered 65-feature tuple. Both model-only frames and the extractor's metadata-prefixed frames are supported. `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python tests/studio/test_scientific_integrity_rc2_cp3.py -v`: two synthetic tests passed, zero skipped or failed. The prediction check used an in-memory stand-in, verified identical input values and aligned output probabilities, and performed no fitting or deserialization.

F009 remains pending. The RC.1 release manifest has not been cleared for inspection. No model or manifest was opened, no trusted values were inferred from files, and no artifact-load assurance is claimed. CP4 and CP5 remain pending. Publication remains on hold. The recovery bundle includes commit identifiers, patch history, executable synthetic test command evidence and file checksums.

### CP3 completion — F009

The coordinator supplied three SHA-256 values from the RC.1 release manifest in REV-HT-SCI-002-F009-001-R1. Git tree metadata independently confirms manifest blob `fdcf23483babc322793e77af0566dfde07de6aa8`. The gate binds each artifact to its intended role and passes the already verified bytes to the deserializer or JSON decoder. The prior staging-cache definition was retired. Fresh staging results carry the release revision, manifest blob, algorithm, digest field and per-artifact digests into report evidence.

`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python tests/studio/test_scientific_integrity_rc2_cp3.py -v`: three passed, zero skipped or failed. Tests use synthetic artifacts and isolated synthetic digest pins. A role mismatch never reached the deserializer. No release artifact bytes were read. The four earlier commits were published and independently verified at [a7c72c6](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/commit/a7c72c6e115f400b9c224fd8539e42594321d8f7).

### CP4 focused synthetic regression

[F009 publication](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/commit/0adec620399ce79c053436618416a6c785891b8e). All four dedicated suites ran in Cloud: 6 + 3 + 3 + 1 = 13 passed. Three fixture-dependent scripts were copied to an empty temporary project and recorded three genuine skips; zero failures or errors. No warnings were emitted in the captured run. The bilingual test checks 1.04% coverage, production snapshot stamping, JSON export, archive recovery by expected identifier, and rejection of changed content. It isolates data and plotting dependencies. Full UI, PDF output and real EDF measurements were not exercised. The entire results tree has the same Git identity as RC.1.

The sole tracked Studio CI workflow would explicitly check out both frozen joblib files and broader source/test directories. It was not dispatched. Neither the feature-branch push nor a PR targeting the release branch matches its automatic triggers. No authorized GitHub-hosted Windows/Ubuntu run is available for this checkpoint.
