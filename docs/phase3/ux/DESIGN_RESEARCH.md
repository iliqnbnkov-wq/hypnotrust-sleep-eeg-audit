# HypnoTrust Research Studio — Biomedical Workstation UX Design Research

**Task:** HT-P3-006  
**Scope:** Interface architecture, signal visualization, navigation ergonomics, and scientific reporting for `HypnoTrust Research Studio` (`feature/workstation-ux`).  
**Constraint:** Document only actually observed, published capabilities from primary documentation sources.

---

## 1. Reference Analysis

### 1.1 Lunascope (Viewer, Explorer, Outputs)
1. **Source URL:** https://zzz-luna.org/lunascope/ (and Signal Viewer / Explorer documentation at https://zzz-luna.org/lunascope/signal-viewer/ and https://zzz-luna.org/lunascope/explorer/)
2. **Observed Feature:**
   - Persistent sample list / active recording context paired with dockable panels (Viewer, Signals, Annotations, Outputs, Explorer).
   - Synchronized multi-channel PSG trace viewer with custom channel ordering, coloring, per-channel scaling, filtering, and linked hypnogram/annotation overlays.
   - Dedicated time-frequency / spectrogram and PSD inspection areas separated from raw trace scrolling.
   - Outputs dock displaying structured analysis tables with exportable tabular results.
3. **Why It Is Useful:**
   - Keeps recording identity and macro sleep context visible at all times while inspecting micro-level waveforms, eliminating context-switching errors across multi-hour PSG records.
4. **How It Can Improve HypnoTrust:**
   - HypnoTrust previously required switching between pages without a persistent top operational bar, bottom status readout, or collapsible right-side evidence inspector, and placed waveform controls in taller stacked boxes.
5. **Implementation Decision:**
   - Implement a persistent Top Workspace Bar (participant, recording, dataset/cohort, duration, coverage, status, language, theme), a compact Bottom Status Bar (window interval, sampling rates, selected channels, analysis status, data source), and a collapsible Right-Side Evidence Panel on signal/review pages.
   - Keep an integrated hypnogram navigation strip directly synchronized with the EEG Laboratory time axis.

---

### 1.2 EDFbrowser (Teunis van Beelen)
1. **Source URL:** https://teuniz.net/edfbrowser/ and https://www.teuniz.net/edfbrowser/EDFbrowser%20manual.html
2. **Observed Feature:**
   - Channel labels and physical units anchored beside stacked waveforms with restrained, high-contrast backgrounds and distinct trace colors.
   - Compact signal toolbar for page duration (time base), amplitude sensitivity, filter toggles, and montage/channel selection.
   - Interactive annotation list and editor where clicking an annotation immediately jumps the signal viewport to the event onset and highlights the span; keyboard/button shortcuts step by full pages or fractional increments.
   - Bottom timeline scrubbing and rectangular mouse zoom over transient waveforms.
3. **Why It Is Useful:**
   - Allows neurophysiologists and researchers to scan 8-hour nights rapidly while maintaining exact physical-unit grounding (`µV`, `%`, `bpm`) and one-click verification of flagged intervals.
4. **How It Can Improve HypnoTrust:**
   - Improves trace density and reduces vertical scrolling in the EEG Laboratory by placing channel selection, window duration presets (`10 s`, `30 s`, `60 s`, `120 s`, `300 s`), amplitude scaling, raw vs. filtered display mode, timestamp jump, and epoch/window stepping into a single compact toolbar directly above the waveforms.
5. **Implementation Decision:**
   - Build a unified EEG Laboratory toolbar with preset window durations (`10 s`, `30 s`, `60 s`, `120 s`, `300 s`), amplitude presets + custom scale, Raw / Filtered / Overlay display toggle, direct timestamp jump, Previous/Next Window, and Previous/Next 30 s Epoch stepping.
   - Render stacked WebGL (`Scattergl`) traces with explicit physical units per row, unified vertical crosshairs, shaded event spans, and an explicit caption noting visualization downsampling vs. full-sample calculation.

---

### 1.3 MNE-Python (`mne.io.Raw.plot` & `mne.Report`)
1. **Source URL:** https://mne.tools/stable/generated/mne.io.Raw.html and https://mne.tools/stable/generated/mne.Report.html
2. **Observed Feature:**
   - `Raw.plot()` separates channel picks, time duration, per-channel-type amplitude `scalings`, DC offset/filter presentation, and interactive annotation spans without mutating underlying raw signal arrays.
   - `mne.Report` compiles structured, provenance-tracked HTML documents organized by section (recording metadata, raw/PSD figures, events, limitations) with clean visual hierarchy.
3. **Why It Is Useful:**
   - Enforces strict separation between *display state* (zoom, scale, channel visibility, exploratory display filters) and *scientific computation / stored raw data*.
4. **How It Can Improve HypnoTrust:**
   - Prevents users from mistaking exploratory display filters or downsampled WebGL traces for altered raw signals or clinical results, and structures the Reports workspace with clear section selection, live preview, coverage, and provenance.
5. **Implementation Decision:**
   - Preserve all existing backend functions (`signal_io.py`, `spectral.py`, `sleep.py`, `quality.py`, `report.py`) untouched; treat all UX display controls (amplitude scale, channel visibility, raw vs. filtered comparison, windowing) strictly as view parameters with explicit provenance badges.
   - Enhance the Reports workspace with configurable section previews, selected evidence figures, coverage summary, and scientific limitations alongside HTML, PDF, CSV, and JSON exports.

---

### 1.4 Luna (Sample Lists, Commands & `destrat` Tables)
1. **Source URL:** https://zzz-luna.org/luna/ and https://zzz-luna.org/luna/luna/args/
2. **Observed Feature:**
   - Explicit sample-list indexing binding each analysis output to a specific participant, night, channel stratifier (`CH`), frequency/band stratifier (`F`, `B`), and command provenance.
   - Structured tabular outputs (`destrat`) distinguishing recording-level, participant-level, and epoch/window-level strata.
3. **Why It Is Useful:**
   - Prevents ecological fallacy and accidental mixing of windows, recordings, and participants in multi-night sleep cohorts (e.g., 2 nights per participant in Sleep-EDF).
4. **How It Can Improve HypnoTrust:**
   - Clarifies cohort tables, dataset inventories, and N2–N3 transition analytics by explicitly labeling aggregation level (window vs. transition vs. recording vs. participant) and keeping synthetic vs. imported cohorts strictly separated.
5. **Implementation Decision:**
   - Use dense, paginated/scrollable tabular views with explicit provenance tags (`Synthetic`, `Imported`, `Pending`, `Complete`, `Unavailable`) and clear stratum indicators across Overview, Participants, Recording Library, Cohort Analytics, and Transition Explorer.

---

### 1.5 Compumedics Profusion Sleep (PSG Review Workstation)
1. **Source URL:** https://www.compumedics.com.au/ (Profusion Sleep PSG acquisition and review documentation)
2. **Observed Feature:**
   - Full-night interactive hypnogram paired with synchronized multi-modal PSG traces (EEG, EOG, EMG, airflow, thoracic/abdominal effort, SpO2, heart rate) and mapped respiratory/arousal events.
   - Context-sensitive compact toolbars minimizing deep menu hierarchies during epoch-by-epoch review.
   - Rapid navigation between macro-level night trends (hypnogram, SpO2 trend) and 30-second micro-level waveform epochs.
3. **Why It Is Useful:**
   - Establishes the canonical clinical/research PSG workflow: macro night overview → event/transition selection → synchronized multi-channel micro verification → human adjudication.
4. **How It Can Improve HypnoTrust:**
   - Guides the Sleep Architecture, Findings (`Recording → Finding → Supporting signals → Explanation → Expert review`), and Respiratory Research workspaces so that neurologists and sleep researchers immediately recognize the layout grammar.
5. **Implementation Decision:**
   - Pair full-night hypnograms and event timelines with one-click epoch/finding jump into the EEG Laboratory.
   - Clearly separate reference annotations from model predictions (different trace styles/tracks and explicit legends) and separate expert respiratory annotations from experimental candidate detections (with no clinical AHI computation from unvalidated detections).

---

## 2. Synthesis: Workstation UX Architecture Decisions

| Design Principle | Workstation Implementation |
| --- | --- |
| **Restrained Scientific Aesthetic** | Sharp 4px (`0.25rem`) radii, 1px hairline borders, tabular numerals (`font-variant-numeric: tabular-nums`), zero decorative gradients, zero glassmorphism, zero emoji navigation. |
| **Dual Purpose Themes** | **Light Mode** ("Clinical Paper / Presentation"): high-contrast `#F4F7FA` / `#FFFFFF` surfaces with deep slate ink `#102030` and teal-navy accent `#0B5D5B` for university talks and PDFs. **Dark Mode** ("Night Lab"): low-glare `#0B131E` / `#111C2A` surfaces with `#E3ECF5` ink and `#3ECBB8` trace accent for extended EEG inspection. |
| **Persistent Context** | Sidebar navigation (`Workspace`, `Signal Analysis`, `Research`, `System`), sticky Top Workspace Bar, collapsible Right-Side Evidence Panel, and Bottom Operational Status Bar. |
| **Performance & Bounded Rendering** | Paginated tables and review budgets (`Top 10`, `Top 25`, `Top 50`, `Top 100`, `%`, `All`) so 50,000+ findings never lock the browser; bounded EDF window reads (`<= 300 s`, `<= 600,000` samples/ch) with `@st.cache_data` on windowed slices and min-max envelope decimation. |
| **Strict Scientific Honesty** | Explicit badges for `Real Research Data`, `Synthetic Demonstration`, `Experimental Prototype`, and `Unavailable`; never mutates backend calculations or registry schemas. |
