# Frontend Integration Contracts (Codex HT-P3-004 & Claude HT-P3-005)

**Contract Module:** `src/hypnotrust/studio/ux/contracts.py`  
**Synthetic Fixtures:** `src/hypnotrust/studio/ux/fixtures.py`

---

## 1. Codex Integration Contract — Intelligent Findings & Prioritization (HT-P3-004)

### 1.1 Required Finding Fields (`FindingContract` / `REQUIRED_FINDING_FIELDS`)
Each finding row supplied to `page_findings.py` and `shell.render_evidence_panel` must provide:

| Field | Type | Description |
| --- | --- | --- |
| `id` | `str` | Unique deterministic finding or consolidated group ID |
| `recording` | `str` | Recording UUID |
| `participant` | `str` | Pseudonymous participant ID |
| `analysis` | `str` | Source analysis ID |
| `source` | `str` | Origin (`quality`, `deviations`, `staging`, `observations`, or consolidated module tag) |
| `category` | `str` | One of `signal_quality`, `technical_artifact`, `spectral_deviation`, `temporal_deviation`, `stage_uncertainty`, `unusual_transition`, `sleep_architecture`, `respiratory_observation` |
| `method` | `str` | i18n key or method name |
| `channel_index` | `int` | `>= 0` for channel-specific events, `-1` for whole-epoch/multi-channel |
| `channel` | `str` | Channel label |
| `start`, `end` | `float` | Elapsed seconds (`end >= start`) |
| `value`, `score` | `float \| None` | Measured value and prioritization score |
| `unit` | `str \| None` | Physical unit (`µV`, `fraction`, `robust z`, `probability`, `s`, etc.) |
| `reference` | `dict` | Reference/baseline metadata (`rule`, `median`, `mad`, `scope`, `stage`, `source`) |
| `threshold` | `dict` | Rule/threshold metadata |
| `priority` | `Literal["priority_high", "review", "informational"]` | Technical review priority (NOT clinical severity) |
| `review_status` | `Literal["unreviewed", "reviewed", "artifact", "variation", "expert"]` | Validated via `VALID_REVIEW_STATUSES` |
| `analysis_config` | `dict` | Provenance / configuration snapshot |
| `limitations` | `str` | i18n key or explicit scientific limitation string |

### 1.2 Filtering, Review Budgets & Navigation (`FindingsQuery`)
- **Filters:** `categories`, `priorities`, `review_statuses`, `search_text` (token-matched across `id`, `channel`, `method`, `category`, `review_status`, `source`).
- **Review Budgets (`REVIEW_BUDGETS`):** `budget_top_10`, `budget_top_25`, `budget_top_50`, `budget_top_100`, `budget_pct_10`, `budget_pct_25`, `budget_all`.
- **Navigation:** `jump_to_ux_lab(recording, start, end, channel_index)` routes directly to the EEG Laboratory centered on `[start, end]` with the target channel selected.
- **Validation:** `validate_finding_contract(item)` returns missing/invalid fields before rendering.
- **Loading Behavior:** `findings_page` slices to the selected review budget before building the Plotly timeline and paginated table (`15/25/50/100` rows/page), keeping UI latency bounded even when 50,000+ evidence items exist.

### 1.3 How Codex Can Integrate Without Modifying Scientific Backends
1. Return consolidated/prioritized finding dicts matching `REQUIRED_FINDING_FIELDS` from a function (e.g. `prioritized_findings(registry, recording)`).
2. In `src/hypnotrust/studio/ux/page_findings.py`, add a third source mode or replace `collect_findings(ui.registry, rec)` with the Codex engine call while passing the resulting list into `filter_findings(...)`.
3. Persist human adjudication via existing `ui.registry.review(finding_id, status, notes)`.

---

## 2. Claude Integration Contract — Respiratory Research (HT-P3-005)

### 2.1 `RespiratoryEventContract`
Synchronized respiratory views expect events tagged explicitly by `origin`:
- `origin="expert_annotation"` — reference human/expert annotations (solid teal/green overlay).
- `origin="experimental_detector"` — experimental candidate detections (dashed amber overlay).
- Fields: `id`, `origin`, `event_type`, `channel`, `start`, `end`, `duration_s`, `desaturation_pct`, `confidence`, `review_status`, `limitations`.

### 2.2 Safety & Display Rules
- Missing channels (`EEG`, `EOG`, `Airflow`, `Thoracic`, `Abdominal`, `SpO2`, `Heart rate`) must be reported as `Unavailable` in the Channel Availability Matrix.
- Clinical indices (e.g., AHI) must **not** be computed or displayed from unvalidated candidate detections.
