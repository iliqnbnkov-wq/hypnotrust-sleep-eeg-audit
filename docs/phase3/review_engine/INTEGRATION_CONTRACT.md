# Local integration contract

The versioned Python contracts are in [review_contracts.py](../../../src/hypnotrust/studio/review_contracts.py). A [synthetic example](synthetic_contract_example.json) is available without the participant registry. JSON encodes tuples as arrays. Clients must treat evidence revisions and group identifiers as opaque strings. The renderer can operate on fixtures.

| Payload | Fields and behavior |
| --- | --- |
| Recording context | Schema, recording and participant IDs, night, SHA-256, elapsed duration, channel descriptors and revision map |
| Signal window request | Recording ID and expected SHA-256, elapsed start and exclusive end, existing channel indices and optional point count |
| Signal window response | Checked recording SHA-256 and exact sample times, units, native rate, finite-sample fraction, optional native PSD and delta measurement |
| Evidence entry | Immutable evidence ID, elapsed interval, channel, original method, category, measurement, unit, threshold, reference, revision and optional supporting IDs |
| Consolidated group | Policy, deterministic ID, identity and extent, lanes, channels, original entries and IDs, source revisions, stage context, human review status |
| Review priority | Normalized component values or null, weights, factors, score 0–100, quality state, conflicting-evidence flag and policy version |
| Review decision | Exact group ID, state, notes, correction and UTC timestamp. Revisions append. Mapping to other group membership is advisory |
| Budget configuration | Kind, amount and scope. Time is the per-recording interval union. Complete and touched 30-second epochs are separate |
| Capability assessment | Version, recording ID, map of method status, exact reason codes, required channels and observed evidence |
| Report configuration | Scope, pinned original revisions and policies, filters, budget metadata and exactly selected group IDs |
| Laboratory navigation | Recording ID, absolute elapsed bounds and optional original channel index |
| Error states | Invalid interval, invalid scope, unavailable prerequisites, unverified source, stale selection and immutable group snapshot mismatch |

Core entry points are `recording_context`, `window_response`, `build_groups`, `ranked_groups`, `select_budget`, `assess_capabilities` and `build_report`. User decisions use `save_group_review` and `group_history`. A stale report selection requires rebuilding the queue from its new evidence revisions. Missing data use null or reason codes. Repeated samples and references carry their analysis provenance. The current implementation keeps all exchanges local.

## Respiratory integration

`ht-respiratory-evidence/1` binds a recording SHA-256, elapsed time base, present channel indices, verified alignment and alignment provenance. Separate lists hold expert reference intervals and experimental candidates. Each event carries source type, channel provenance, elapsed bounds, event label and optional uncertainty. A candidate or descriptive observation supplies no expert reference label. Endpoint assessment requires airflow, effort, usable SpO₂, and a reference revision with verified alignment. The current software reserves that capability for future integration. The synthetic fixture illustrates the data exchange and requires no clinical inputs.
