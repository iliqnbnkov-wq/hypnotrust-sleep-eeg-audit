# Test evidence

Tested Git revision: `4962870ed165d387ccc398986d430a69c499a07a`. The exact combined shell trace and test output were retained privately. SHA-256: `bb544ab99d500973f3556d86abd408a0e03168a62e85847fd635a31c0769c6e7`.

| Dedicated unittest script under tests/studio | Passed | What was exercised |
|---|---:|---|
| test_scientific_integrity_rc2_cp1.py | 6 | Evidence strata and measured intervals |
| test_scientific_integrity_rc2_cp2.py | 3 | Scope checks and import/parser boundary |
| test_scientific_integrity_rc2_cp3.py | 3 | Ordered schema, synthetic prediction, synthetic artifact verification |
| test_scientific_integrity_rc2_cp4.py | 1 | English/Bulgarian coverage labels, immutable JSON snapshot, archive restore and tamper detection |

Each command ran from the repository root with the following environment.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.
for n in 1 2 3 4; do
    python tests/studio/test_scientific_integrity_rc2_cp$n.py -v || exit 1
done
```

The following scripts were copied individually into the tests directory of a fresh empty project and run with `python -I <copied-script>`. The temporary project contained no fixtures.

| Script | Recorded skip reason |
|---|---|
| test_edf_integration_sc4001.py | Authorized SC4001 PSG and hypnogram fixtures required |
| test_sc4001_alignment.py | Authorized SC4001 PSG and hypnogram fixtures required |
| test_transition_integration.py | Authorized SC4001 PSG and hypnogram fixtures required |

Final invocation totals: 13 passed, 3 skipped, 0 failures, 0 errors, 0 deselected and no warning output. These are focused unittest results. During CP2 development two earlier harness runs each reported an error because the temporary registry directory was inside a Git worktree. The final test isolates storage and verifies production parser handoff using synthetic inputs.

The sole tracked CI workflow defines Windows and Ubuntu jobs but checks out frozen artifacts. Its automatic triggers exclude this feature branch and release PR base. No authorized hosted run or job ID is available. The recorded tests ran on the implementation commit in Codex Cloud. Full UI and PDF checks were outside this run.
