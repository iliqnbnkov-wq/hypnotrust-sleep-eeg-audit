# HypnoTrust Research Studio — Design System

**Module:** `src/hypnotrust/studio/ux/tokens.py`  
**Themes:** Light ("Clinical Paper / Presentation") and Dark ("Night Lab")

---

## 1. Visual Direction
HypnoTrust Research Studio uses a restrained desktop scientific-instrument aesthetic designed for multi-hour PSG inspection and university/clinical presentations:
- Sharp corners (`3px` buttons/pills, `4px` panels/dataframes) and `1px` hairline borders.
- Tabular numeric alignment (`font-variant-numeric: tabular-nums`) on all timestamps, frequencies, durations, coverage percentages, and counts.
- Zero decorative gradients, zero glassmorphism, zero neon effects, zero emoji navigation (Material Symbols only).

## 2. Centralized Design Tokens (`WorkstationTokens`)

| Token | Light Mode | Dark Mode | Purpose |
| --- | --- | --- | --- |
| `bg_app` | `#F3F6F9` | `#0B131D` | Main workspace background |
| `bg_sidebar` | `#E9EFF5` | `#0F1A26` | Persistent navigation rail |
| `bg_surface` | `#FFFFFF` | `#111E2C` | Cards, toolbars, plots, evidence panel |
| `bg_surface_alt` | `#F8FAFC` | `#162535` | Secondary buttons, alternating rows |
| `border` | `#CBD6E2` | `#2B3E52` | Hairline container & input borders |
| `ink` | `#0F2233` | `#E6EFF7` | Primary text |
| `ink_secondary` | `#2B4358` | `#C2D4E4` | Labels, metadata keys |
| `ink_muted` | `#51687D` | `#8FA7BD` | Captions, axis ticks, secondary hints |
| `accent` | `#075A59` | `#2AB3A6` | Active route, primary action, active preset |
| `focus_ring` | `#0A7C7A` | `#4FD4C6` | Accessible keyboard focus outline (`2px`) |
| `raw_trace` | `#075A59` | `#3FD3C3` | Raw EEG/physiological waveform trace |
| `filtered_trace` | `#1D56A8` | `#77B1FF` | Filtered EEG waveform trace |
| `stage_trace` | `#3D4E99` | `#A6B0FF` | Synchronized hypnogram step trace |

## 3. Typography & Spacing
- **UI Font:** `'IBM Plex Sans', 'Segoe UI', system-ui, -apple-system, sans-serif`
- **Monospace / Numeric Readouts:** `'JetBrains Mono', 'Cascadia Code', Consolas, ui-monospace, monospace`
- **Spacing scale:** `4px` (`xs`), `8px` (`sm`), `12px` (`md`), `18px` (`lg`).

## 4. Semantic Event & Stage Palettes
- **Sleep Stages (`stage_colors`):** Distinct non-confusable hues for `Wake`, `REM`, `N1`, `N2`, `N3`, `Unknown`.
- **Event Overlays (`event_colors`):** Color-coded by category (`signal_quality`, `technical_artifact`, `spectral_deviation`, `temporal_deviation`, `stage_uncertainty`, `unusual_transition`, `sleep_architecture`, `respiratory_observation`).
- **Status Pills (`status_styles`):** High-contrast paired background/foreground/border tokens for `ok`, `info`, `warn`, `danger`, `neutral`, and `synthetic` (explicitly distinguishing synthetic fixtures from real research data).
