# Scientific Review architecture

The existing Findings workspace opens the selected participant and recording. It fetches the latest immutable quality, deviation, staging, and observation revision identifiers. The cache key includes the registry, recording metadata, those identifiers, grouping configuration, and priority configuration. Its bounded eight-entry cache retains compact ranked groups without the full source configuration of each original event. Human decisions are fetched separately from SQLite. The queue filters and budgets operate on the complete group collection and receive pages of 25 entries. The recording timeline uses 100 time bins. Full original evidence and its separate human review load only when the evidence panel opens. Signal preview is restricted to up to four selected channels and 120 seconds. The client can navigate to the existing EEG Laboratory or open the saved report for the exact recording and saved selection.

```mermaid
flowchart LR
    A["Immutable evidence revisions"] --> B["Bounded group sweep"]
    B --> C["Dimensionless research priority"]
    D["Quality assessment"] --> C
    E["Append-only human reviews"] --> C
    C --> F["Filters and coverage budgets"]
    F --> G["Specialist queue and selected signal window"]
    G --> E
    F --> H["Full evidence or selected review report"]
```

Group decisions persist against the exact saved membership and policy. Each edit appends a timestamped revision with a state, notes and human correction. Sources and existing evidence-level reviews retain their separate identities. Exact membership and ambiguous split or merge mappings appear as related history. Review budgets count the union of selected spans per recording. A categorical queue stays distinct by lane.

Verified signal reads hold a per-file digest and stat fingerprint. SHA-256 is streamed on the first verification for a fingerprint. The preview loads a bounded native-rate slice. The normal redraw reuses the bounded 32-entry preview cache. The component returns the actual sample positions and physical units together with a separately labeled Welch estimate. Reports select a compact analysis projection from SQLite and exclude feature arrays that the export does not require. JSON, HTML, CSV and PDF share review totals, capabilities and revised provenance. The two tables for group snapshots and decisions are created idempotently and have indexes by recording and group revision. No separate patient store is required.

The capability assessment checks channel types, units, rates, duration, signal validity, recognized reference epochs, model compatibility, saved analytical prerequisites, and required respiratory evidence. Its bounded probes characterize sampled windows. The separate respiratory evidence contract accepts provenance for later integration. It provides reference and candidate event slots, channel availability, time base and alignment. The respiratory detector and the presentation redesign remain other workstreams.
