"""Deterministic synthetic fixtures for HT-P3-004, HT-P3-005, and EEG Biomarker UX prototypes."""

from __future__ import annotations

import numpy as np

from hypnotrust.studio.findings import CATEGORIES


def synthetic_findings_fixture(recording_id: str = "SYNTH-REC-01", participant: str = "DEMO-A") -> list[dict]:
    """Deterministic 48-item findings fixture conforming to FindingContract (HT-P3-004)."""
    specs = [
        ("signal_quality", "flatline", 0, "EEG Fpz-Cz", 30.0, 35.0, 0.0, "µV", "priority_high", "unreviewed", {"limit": 0.5, "unit": "µV"}),
        ("technical_artifact", "clipping", 0, "EEG Fpz-Cz", 260.0, 265.0, 0.92, "fraction", "priority_high", "unreviewed", {"limit": 0.05, "unit": "fraction"}),
        ("technical_artifact", "high_frequency", 1, "EEG Pz-Oz", 230.0, 241.0, 0.44, "fraction", "review", "unreviewed", {"limit": 0.25, "unit": "fraction"}),
        ("spectral_deviation", "deviation_relative_delta", 0, "EEG Fpz-Cz", 120.0, 125.0, 4.35, "robust z", "review", "unreviewed", {"median": 0.48, "mad": 0.06, "limit": 3.5}),
        ("temporal_deviation", "deviation_rms", 1, "EEG Pz-Oz", 235.0, 240.0, 5.10, "robust z", "review", "expert", {"median": 18.2, "mad": 3.1, "limit": 3.5}),
        ("stage_uncertainty", "uncertain_prediction", -1, "EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal", 85.0, 115.0, 0.46, "probability", "review", "unreviewed", {"limit": 0.65, "unit": "probability", "stage": "N2"}),
        ("unusual_transition", "annotated_stage_reversal", -1, "stage_window", 180.0, 210.0, 30.0, "s", "review", "reviewed", {"limit": 60, "unit": "s", "sequence": ["N3", "N2", "N3"]}),
        ("sleep_architecture", "longest_n3", -1, "stage_window", 90.0, 210.0, 120.0, "s", "informational", "reviewed", {"limit": None, "unit": "s", "n3_runs": 1}),
        ("respiratory_observation", "respiratory_sample", 3, "Airflow", 0.0, 30.0, 0.02, "a.u.", "informational", "unreviewed", {"limit": None, "minimum": -1.0, "maximum": 1.0, "valid_samples": 3000, "sample_fraction": 1.0}),
    ]
    rows: list[dict] = []
    for cycle in range(5):
        for idx, (cat, method, ch_idx, ch_label, s, e, val, unit, prio, rstat, thresh) in enumerate(specs):
            offset = cycle * 60.0 if cycle > 0 else 0.0
            start = round(min(330.0, s + offset * 0.25), 2)
            end = round(min(360.0, start + (e - s)), 2)
            status = rstat if cycle == 0 else ("reviewed" if (cycle + idx) % 3 == 0 else "unreviewed")
            rows.append({
                "id": f"synth-find-{cycle:02d}-{idx:02d}",
                "participant": participant,
                "recording": recording_id,
                "analysis": f"synth-analysis-{cat}",
                "source": "observations" if cat in {"unusual_transition", "sleep_architecture", "respiratory_observation"} else "quality",
                "category": cat if cat in CATEGORIES else "technical_artifact",
                "method": method,
                "channel_index": ch_idx,
                "channel": ch_label,
                "start": start,
                "end": end,
                "value": val,
                "score": val,
                "unit": unit,
                "reference": {"rule": "synthetic_contract_fixture", "median": thresh.get("median"), "mad": thresh.get("mad")},
                "threshold": thresh,
                "priority": prio,
                "review_status": status,
                "review_notes": "Synthetic demonstration item" if status != "unreviewed" else "",
                "analysis_config": {"fixture": "HT-P3-004/synthetic-v1", "synthetic": True},
                "limitations": f"finding_limit_{cat}",
                "is_synthetic": True,
            })
    return rows


def synthetic_respiratory_fixture(start: float = 0.0, span: float = 120.0) -> dict:
    """Deterministic multi-channel PSG respiratory fixture for HT-P3-005 frontend prototype."""
    fs_fast = 50.0
    fs_slow = 1.0
    t_fast = np.arange(round(start * fs_fast), round((start + span) * fs_fast)) / fs_fast
    t_slow = np.arange(round(start * fs_slow), round((start + span) * fs_slow)) / fs_slow

    apnea_1 = (t_fast >= 32.0) & (t_fast < 46.0)
    hypopnea_1 = (t_fast >= 78.0) & (t_fast < 92.0)
    missing_mask = (t_fast >= 58.0) & (t_fast < 63.0)
    artifact_mask = (t_fast >= 12.0) & (t_fast < 15.0)

    eeg = 22.0 * np.sin(2 * np.pi * 2.5 * t_fast) + 8.0 * np.sin(2 * np.pi * 10.5 * t_fast)
    eeg[artifact_mask] += 180.0 * np.sin(2 * np.pi * 22.0 * t_fast[artifact_mask])
    eog = 15.0 * np.sin(2 * np.pi * 0.45 * t_fast)

    airflow = np.sin(2 * np.pi * 0.24 * t_fast)
    airflow[apnea_1] *= 0.08
    airflow[hypopnea_1] *= 0.45
    airflow[missing_mask] = np.nan

    thoracic = 0.9 * np.sin(2 * np.pi * 0.24 * t_fast - 0.15)
    thoracic[apnea_1] *= 0.65  # obstructive-like persistent effort
    thoracic[hypopnea_1] *= 0.55

    abdominal = 0.85 * np.sin(2 * np.pi * 0.24 * t_fast + 0.20)
    abdominal[apnea_1] *= 0.60
    abdominal[hypopnea_1] *= 0.50

    spo2 = np.full_like(t_slow, 96.8, dtype=float)
    desat_1 = np.exp(-0.5 * ((t_slow - 50.0) / 5.5) ** 2) * 5.2
    desat_2 = np.exp(-0.5 * ((t_slow - 96.0) / 5.0) ** 2) * 3.8
    spo2 = np.clip(spo2 - desat_1 - desat_2, 85.0, 100.0)

    heart_rate = 64.0 + 4.0 * np.sin(2 * np.pi * t_slow / 45.0) + 7.0 * np.exp(-0.5 * ((t_slow - 51.0) / 4.0) ** 2)

    signals = [
        {"label": "EEG Fpz-Cz", "kind": "EEG", "unit": "µV", "fs": fs_fast, "time": t_fast, "values": eeg, "available": True},
        {"label": "EOG horizontal", "kind": "EOG", "unit": "µV", "fs": fs_fast, "time": t_fast, "values": eog, "available": True},
        {"label": "Airflow (nasal)", "kind": "Airflow", "unit": "a.u.", "fs": fs_fast, "time": t_fast, "values": airflow, "available": True},
        {"label": "Thoracic effort", "kind": "Thoracic", "unit": "a.u.", "fs": fs_fast, "time": t_fast, "values": thoracic, "available": True},
        {"label": "Abdominal effort", "kind": "Abdominal", "unit": "a.u.", "fs": fs_fast, "time": t_fast, "values": abdominal, "available": True},
        {"label": "SpO2", "kind": "SpO2", "unit": "%", "fs": fs_slow, "time": t_slow, "values": spo2, "available": True},
        {"label": "Heart rate", "kind": "Heart rate", "unit": "bpm", "fs": fs_slow, "time": t_slow, "values": heart_rate, "available": True},
    ]

    expert_events = [
        {
            "id": "resp-exp-01",
            "origin": "expert_annotation",
            "event_type": "Annotated respiratory event (reference)",
            "channel": "Airflow (nasal)",
            "start": 32.0,
            "end": 46.0,
            "duration_s": 14.0,
            "desaturation_pct": 5.2,
            "confidence": None,
            "review_status": "reviewed",
            "limitations": "Deterministic synthetic reference fixture",
        },
    ]
    candidate_events = [
        {
            "id": "resp-cand-01",
            "origin": "experimental_detector",
            "event_type": "Flow reduction candidate",
            "channel": "Airflow (nasal)",
            "start": 32.5,
            "end": 45.5,
            "duration_s": 13.0,
            "desaturation_pct": 5.2,
            "confidence": 0.84,
            "review_status": "unreviewed",
            "limitations": "Experimental prototype candidate — not clinically validated",
        },
        {
            "id": "resp-cand-02",
            "origin": "experimental_detector",
            "event_type": "Flow reduction candidate",
            "channel": "Airflow (nasal)",
            "start": 78.0,
            "end": 92.0,
            "duration_s": 14.0,
            "desaturation_pct": 3.8,
            "confidence": 0.61,
            "review_status": "unreviewed",
            "limitations": "Experimental prototype candidate — not clinically validated",
        },
    ]
    technical_intervals = [
        {"kind": "technical_artifact", "channel": "EEG Fpz-Cz", "start": 12.0, "end": 15.0, "label": "HF artifact"},
        {"kind": "missing_signal", "channel": "Airflow (nasal)", "start": 58.0, "end": 63.0, "label": "Missing Airflow samples"},
    ]
    return {
        "signals": signals,
        "expert_events": expert_events,
        "candidate_events": candidate_events,
        "technical_intervals": technical_intervals,
        "is_synthetic": True,
    }


def synthetic_biomarker_cohort_fixture() -> list[dict]:
    """Deterministic synthetic participant-level exploratory EEG comparison rows."""
    return [
        {"participant": "SYNTH-P01", "night": 1, "channel": "EEG Fpz-Cz", "relative_delta": 0.44, "relative_theta": 0.21, "relative_alpha": 0.19, "relative_beta": 0.11, "alpha_peak_hz": 9.8, "dominant_hz": 2.4, "spectral_entropy": 0.74, "hjorth_complexity": 1.62, "provenance": "Synthetic benchmark"},
        {"participant": "SYNTH-P02", "night": 1, "channel": "EEG Fpz-Cz", "relative_delta": 0.39, "relative_theta": 0.24, "relative_alpha": 0.22, "relative_beta": 0.12, "alpha_peak_hz": 10.1, "dominant_hz": 2.8, "spectral_entropy": 0.78, "hjorth_complexity": 1.71, "provenance": "Synthetic benchmark"},
        {"participant": "SYNTH-P03", "night": 1, "channel": "EEG Fpz-Cz", "relative_delta": 0.51, "relative_theta": 0.19, "relative_alpha": 0.16, "relative_beta": 0.09, "alpha_peak_hz": 9.1, "dominant_hz": 1.9, "spectral_entropy": 0.69, "hjorth_complexity": 1.48, "provenance": "Synthetic benchmark"},
        {"participant": "SYNTH-P04", "night": 1, "channel": "EEG Fpz-Cz", "relative_delta": 0.42, "relative_theta": 0.22, "relative_alpha": 0.20, "relative_beta": 0.12, "alpha_peak_hz": 10.4, "dominant_hz": 3.0, "spectral_entropy": 0.76, "hjorth_complexity": 1.66, "provenance": "Synthetic benchmark"},
    ]
