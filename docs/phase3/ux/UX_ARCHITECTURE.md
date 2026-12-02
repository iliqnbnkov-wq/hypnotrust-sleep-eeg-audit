# HypnoTrust Research Studio — UX Architecture

**Entrypoint:** `app/studio_ux.py` (delegating to `src/hypnotrust/studio/ux/app.py`)  
**Legacy Entrypoint Preserved:** `app/studio.py` remains untouched and functional.

---

## 1. Package Layout

```text
app/
  studio.py                      # Preserved original entrypoint
  studio_ux.py                   # New biomedical workstation UX entrypoint
src/hypnotrust/studio/ux/
  __init__.py                    # Package export
  app.py                         # Shell orchestration, routing, evidence split layout
  tokens.py                      # Light/Dark tokens, CSS injection, Plotly layout helpers
  i18n.py                        # Extended EN/BG biomedical vocabulary
  shell.py                       # Sidebar, Top Bar, Evidence Panel, Status Bar, Pagination
  contracts.py                   # HT-P3-004 / HT-P3-005 frontend data contracts & budgets
  fixtures.py                    # Deterministic synthetic fixtures (labeled synthetic)
  pages_workspace.py             # Overview, Participants, Recording Library, Datasets
  page_lab.py                    # Flagship EEG Laboratory + synchronized spectral views
  pages_analysis.py              # Sleep Architecture, Quality, Deviations, Reliability
  page_findings.py               # Intelligent Findings + review budgets + evidence preview
  pages_research.py              # Cohort Analytics, Transitions, Respiratory, Biomarkers, Reports, Settings, Docs
```

## 2. Workstation Layout Anatomy
1. **Left Sidebar:** Brand header, persistent `active_recording` selector, and 4 logical navigation groups (`Workspace`, `Signal Analysis`, `Research`, `System`) with Material icons.
2. **Top Workspace Bar:** Displays active workspace title, participant ID, recording short ID / night, dataset pill, duration (`h` and `s`), actual analyzed coverage `%`, recording status pill, `EN | BG` language switch, `Light | Dark` theme switch, and collapsible `Evidence Panel` toggle.
3. **Main Canvas + Collapsible Right-Side Evidence Panel:** On signal/review pages (`lab`, `sleep`, `quality`, `deviations`, `findings`, `breathing`), splits `3.25 : 1.15` when open to inspect selected event metadata, measured vs. reference values, detection method, review status, supporting explanation, scientific limitations, and one-click jump to EEG Lab.
4. **Bottom Operational Status Bar:** Displays active window interval (`start–end s / duration s`), sampling rates, selected channels, workflow completion status, and data source.

## 3. Performance & Scientific Isolation
- Bounded EDF window reads (`<= 300 s`, `<= 600,000` samples/ch) cached via `@st.cache_data(max_entries=32)` in `page_lab.py`.
- Min-max envelope trace decimation (`trace_indices(..., limit=3200)`) with explicit UI notice; all spectral, quality, and staging calculations use exact backend functions (`spectral.py`, `quality.py`, `sleep.py`, `findings.py`, `report.py`) without modification.
- Paginated tables (`15 / 25 / 50 / 100` rows per page) and Findings Review Budgets (`Top 10`, `Top 25`, `Top 50`, `Top 100`, `10%`, `25%`, `All`) prevent rendering 50,000+ rows into the browser DOM at once.
