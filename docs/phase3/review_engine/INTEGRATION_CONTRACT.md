# Local integration contract

The local Python entry point for Workstation clients is [ReviewBackend](../../../src/hypnotrust/studio/review_backend.py). The versioned payloads are in [review_contracts.py](../../../src/hypnotrust/studio/review_contracts.py). A [synthetic example](synthetic_contract_example.json) is available without the participant registry. JSON encodes tuples as arrays. Treat evidence revisions and group identifiers as opaque strings.

| Payload | Fields and behavior |
| --- | --- |
| Recording context | Schema, recording and participant IDs, night, SHA-256, elapsed duration, original channel descriptors and completed analysis and reference revision pointers |
| Signal window request | Recording ID and expected SHA-256, elapsed start and exclusive end, channel indices, optional display or native mode, optional display point count |
| Signal window response | Checked recording SHA-256, exact sample times in the requested interval, recorded and returned units, native rate, finite-sample fraction and optional native PSD and delta measurement |
| Hypnograms | Separate annotated and predicted series with the original 30 s epoch starts, source revisions, observed bounds and recording hash |
| Spectral summary | Measured spectral result, saved settings and coverage, physical units, source analysis revision and timestamp |
| Evidence entry | Immutable evidence ID, elapsed interval, channel, original method, category, measurement, unit, threshold, reference, revision and optional supporting IDs |
| Consolidated group | Policy, deterministic ID, identity and extent, lanes, channels, original entries and IDs, source revisions, stage context, human review status |
| Review priority | Normalized component values or null, weights, factors, score 0–100, quality state, conflicting-evidence flag and policy version |
| Review decision | Exact group ID, expected latest decision revision, state, notes, correction and UTC timestamp. Revisions append. Mapping to other group membership is advisory |
| Budget configuration | Kind, amount and scope. Time is the per-recording interval union. Complete and touched 30-second epochs are separate |
| Capability assessment | Version, recording ID, map of method status, exact reason codes, required channels and observed evidence |
| Report configuration | Scope, pinned original revisions and policies, filters, budget metadata and exactly selected group IDs |
| Laboratory navigation | Recording ID, absolute elapsed bounds and optional original channel index |
| Error states | Invalid interval or scope, unavailable prerequisites, unverified source, stale revisions, mismatched group snapshot or changed human review revision |

### Workstation operations

| Operation | Usage |
| --- | --- |
| `context(recording_id)` | Pass the returned context to subsequent calls. It binds the participant, recording hash and complete analysis revisions at capture time. |
| `signal(request)` | Map elapsed time and channel indices directly. Use `sampling="native"` for measurements and cursor selection and `sampling="display"` for bounded chart payloads. |
| `hypnograms(context, start, end)` | Return just the overlapping epochs. `reference` and `prediction` are independent. Null marks a missing series. The reference series preserves the companion digest or verified embedded source. The prediction preserves the saved staging version and its available model metadata. |
| `spectral_summary(context)` | Use the saved record or interval spectrum with its original coverage settings. Window spectrum from `signal()` is a separate calculation. |
| `queue(context, budget, grouping=..., priority=..., lane=..., offset=0, limit=25)` | Apply the same grouping and ranking functions as the science app. The page carries compact groups and the selection carries the complete IDs for the budget. |
| `group(context, group_id, grouping=..., priority=...)` | Load original evidence, latest adjudication and the full decision history for one group. |
| `decide(context, group_id, state, expected_revision=..., notes=..., correction=..., grouping=...)` | Pass the most recent decision ID or null for a first decision. `review_conflict` requires refreshing the group. The evidence and previous decisions remain addressable. |
| `report(context, format, language, selection=...)` | Export offline bytes for `html`, `pdf`, `csv` or `json` in `bg` or `en`. The selection comes from `queue()`. With no selection the scope is all evidence. Refresh the context on `review_context_stale`. |

Signal intervals are `[start, end)` on each channel's native sample grid. A window permits up to 300 seconds and eight channels. Native mode allows up to 600,000 samples across the response. An empty trace on a lower-rate channel has no samples and a null valid fraction. Electrical channel units V, mV, µV and nV normalize to µV. The native-rate Welch spectrum uses µV²/Hz, the integrated delta band uses µV², and relative band power in the saved spectrum is a fraction. The display point limit affects only the chart coordinates. Store sampling frequencies and native units by channel, since respiratory signals can have different clocks and physical units.

The original UX `ReviewSource.findings/events/save` interface remains suitable for per-evidence actions through `findings` and `Registry.review`. The grouped queue has its own IDs, priority scale and decision history. Group priority schedules research work. For a `TimeWindow` with a start and span, request the interval from start through start plus span. Apply the same elapsed axis to EEG, hypnograms and respiratory overlays. [Workstation handover](UX_BACKEND_HANDOVER.md)

## Respiratory integration

`ht-respiratory-evidence/1` binds a recording SHA-256, elapsed time base, present channel indices, verified alignment and alignment provenance. Separate lists hold expert reference intervals and experimental candidates. Each event carries source type, channel provenance, elapsed bounds, event label and optional uncertainty. A candidate or descriptive observation supplies no expert reference label. Endpoint assessment requires airflow, effort, usable SpO₂, and a reference revision with verified alignment. The current software reserves that capability for future integration. The synthetic fixture illustrates the data exchange and requires no clinical inputs.

The Workstation respiratory `origin` values `expert_annotation` and `experimental_detector` map to `expert_reference` and `experimental_candidate` in the backend schema. Preserve alignment provenance and the channel mapping when deriving the overlays. Oxygen values, desaturation, or confidence unavailable at the source stay null. An unaligned series can be listed with its cause and is excluded from a synchronized endpoint comparison.
