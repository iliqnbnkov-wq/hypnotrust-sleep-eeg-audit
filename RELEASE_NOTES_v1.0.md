# HypnoTrust Research Edition · v1.0.0-rc.1

**Candidate prepared 2026-12-05**

Research and educational use only. No diagnostic or therapeutic claims.

- Release branch `release/hypnotrust-research-v1.0`
- Accepted product commit `45de6e9ff1324ffafd0eca5f584ce55584983f06`
- Complete accepted Git tree `c9777e8da1696a187fc2f597b4cf035112707c7f`
- Independent acceptance commit `2f529ddecc7dac7f289c4cc0b5e273a29a47e84e`, **PASS for controlled research integration**
- Proposed integration base `main` at `fcd9a5f5bc0d87745d48c6134421849039d4f438`

[Accepted product revision](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/commit/45de6e9ff1324ffafd0eca5f584ce55584983f06) · [AUD-R04](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/blob/2f529ddecc7dac7f289c4cc0b5e273a29a47e84e/audit/ht-p3-aud-r04/REPORT.bg.md) · [Release manifest](RELEASE_MANIFEST.json)

## Release contents

The unified Workstation covers a research recording from EDF/EDF+ import through synchronized signal and hypnogram inspection, spectral measurements, QC, findings, specialist review and bilingual reports. The audit trail distinguishes reference annotations, measured values, model predictions and human decisions.

Only release documentation and CI configuration are layered on the accepted product commit. The [manifest](RELEASE_MANIFEST.json) lists the exact change paths, Git object identities and SHA-256 digests of the approved runtime files. The [changelog](CHANGELOG.md) distinguishes accepted product capabilities from the release preparation.

## Verification checklist

| Check | Evidence |
| --- | --- |
| Product tree and ancestry | The branch started at the accepted commit with all 218 tracked entries and the exact tree listed above. The manifest identifies the production trees and frozen paths for comparison. |
| Independent research acceptance | AUD-01–06 and AUD-R01–R04 are pinned in the [scientific validation record](SCIENTIFIC_VALIDATION.md). R04-F01 is a nonblocking P3. Evidentiary archives require a separately stored trusted report ID. [Known limitations](KNOWN_LIMITATIONS.md) |
| Fresh Windows install and syntax | Local CPython 3.12.10 in a new virtual environment, requirements and pytest 9.2.0 installed, `pip check` clean, syntax compilation successful. |
| Local startup smoke | On the Windows test machine the Workstation was HTTP-ready in 1.092 s and first-render ready in 6.9188 s. The previous Studio took 1.0789 s and 2.8274 s respectively. These are single-run measurements. |
| Synthetic EDF and review | Local one-hour run analyzed 1,440 channel-windows and produced 26 original evidence entries in 9 selected groups, with 45.0 s of unique coverage. JSON, CSV, HTML and PDF were generated. Peak process RSS was 227.47 MiB. |
| Full Studio selection and both languages | Local Windows outcome **288 passed, 10 subtests passed**, with two scikit-learn warnings in a single-class metric fixture. The suite covers native signal, spectral/QC, specialist decisions, revision and export scope, trusted-archive verification, and both locales. |
| Clean Windows and Ubuntu CI | The Windows and Ubuntu 24.04 jobs use CPython 3.12.10 in new environments, with the same Studio test selection, `pip check`, syntax, two startup checks and the one-hour synthetic workload. Consult the run corresponding to the published head. [Candidate CI runs](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/workflows/studio-ci.yml?query=branch%3Arelease%2Fhypnotrust-research-v1.0) |
| Reproduction and demonstration | [Windows and Ubuntu setup in English](INSTALLATION_EN.md) · [Инсталиране на български](INSTALLATION_BG.md) · [Синтетична демонстрация](DEMONSTRATION_GUIDE_BG.md) |
| Integration and publication | One consolidated Draft PR targeting `main`. Integration and any stable publication are owner decisions. Earlier drafts are preserved. |

CI pins Ubuntu 24.04 because the initial Ubuntu 26.04 runner could not provision Python 3.12.10. That attempt stopped at runtime setup. [Initial Ubuntu CI log](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/actions/runs/47569495100/job/145828809787)

## Existing pull request disposition

This inventory describes the proposed disposition. The drafts and their branches remain available for the owner.

| Draft | Verified head at preparation | Disposition for this candidate |
| --- | --- | --- |
| [#2](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/2) | `c856b8481bb50a3cf1df358bb2039391cbf3309b` | Older documentation and Copilot proposal. Head is outside the accepted ancestry. Separate owner decision. |
| [#3](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/3) | `98de00ef6da3c3445915f7c941997334934c4291` | Older scientific portfolio proposal against E1. Head is outside the accepted ancestry. Separate owner decision. |
| [#4](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/4) | `376d923f57537c7c24e45ac6de7182d217077e04` | Historical UX proposal. Its exact head is outside the accepted ancestry. The accepted product includes the integrated Workstation. |
| [#5](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/5) | `754034de0e0c88c51c4bdba6bb71bbf1f09e6176` | Historical UX V2 proposal. Its exact head is outside the accepted ancestry. The accepted product includes the integrated Workstation. |
| [#6](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/6) | `428e424e0c1b19514d4a10cf476d505cf5582960` | Unified integration head is already an ancestor of the accepted product. |
| [#7](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/7) | `1a488903c5221df657d09857e137d98fb7ce2c4a` | Final audit remediation head is already an ancestor of the accepted product. |
| [#8](https://github.com/iliqnbnkov-wq/hypnotrust-sleep-eeg-audit/pull/8) | `45de6e9ff1324ffafd0eca5f584ce55584983f06` | Archive integrity head is the accepted product revision. |

Audit publications remain at their original immutable SHAs. The candidate is constructed through Git ancestry from the accepted product. Licence selection and stable publication remain owner decisions.
