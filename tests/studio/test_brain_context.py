"""Signal Map brain context: literature data, wording rules and the page panel (synthetic data only)."""

import ast
from pathlib import Path
import re

import pytest

from hypnotrust.studio import brain_context
from hypnotrust.studio.brain_context import (EVIDENCE, STRUCTURE_REGIONS, electrode_info, epoch_hints,
                                             features_for_channel, load)
from hypnotrust.studio.i18n import MESSAGES
from hypnotrust.studio.signal_map import describe_channel

ROOT = Path(__file__).resolve().parents[2] / "src" / "hypnotrust" / "studio"


def _card(label, kind, fs=100.0):
    return describe_channel({"label": label, "kind": kind, "fs": fs})


def test_data_is_complete_and_sourced():
    data = load()
    for name, feature in data["features"].items():
        assert feature["structures"], name
        for structure in feature["structures"]:
            assert structure["evidence"] in EVIDENCE
            assert structure["sources"]
            for key in structure["sources"]:
                assert data["sources"][key].get("doi") or data["sources"][key].get("pmid")
            assert structure["id"] in STRUCTURE_REGIONS
    for key in data["electrode_sources"]:
        assert key in data["sources"]
    trn = [s for f in ("spindles_slow", "spindles_fast") for s in data["features"][f]["structures"]
           if s["id"] == "thalamic_reticular_nucleus"]
    assert all({"andrillon2011", "makmccully2017"} <= set(s["sources"]) for s in trn)


@pytest.mark.parametrize("site,brodmann,first,share,mni", [
    ("Fpz", "BA10", "frontal_pole", 100, (-0.29, 69.71, 13.71)),
    ("Cz", "BA4", "precentral_gyrus", 87, (-0.47, -24.64, 80.16)),
    ("Pz", "BA7", "precuneus", 60, (-1.94, -69.12, 66.04)),
    ("Oz", "BA18", "occipital_pole", 100, (-2.49, -102.67, 9.10)),
])
def test_electrode_values_follow_scrivener_and_reader(site, brodmann, first, share, mni):
    info = electrode_info(site.upper())
    assert info["brodmann"] == brodmann and info["cortex"][0] == [first, share]
    assert info["mni_mean"] == pytest.approx(mni, abs=0.01)
    assert electrode_info("T7") is None


def test_sleep_edf_channels_map_to_features():
    data = load()
    assert {"slow_waves", "k_complexes", "spindles_slow"} <= set(features_for_channel(_card("EEG Fpz-Cz", "EEG")))
    assert {"alpha", "spindles_fast"} <= set(features_for_channel(_card("EEG Pz-Oz", "EEG")))
    assert features_for_channel(_card("EOG horizontal", "EOG")) == ["rem_eye_movements"]
    assert features_for_channel(_card("EMG submental", "EMG", 1.0)) == ["atonia"]
    assert data["features"]["rem_eye_movements"]["non_brain_signal"] and data["features"]["atonia"]["non_brain_signal"]


def test_parietal_channel_lists_spindles():
    assert "sm_feature_spindles" in _card("EEG Pz-Oz", "EEG")["features"]


def _page_keys():
    source = (ROOT / "ux" / "page_signal_map.py").read_text(encoding="utf-8")
    return set(re.findall(r"""["'](sm_brain_[a-z_]+?)["']""", source))


def test_every_text_is_translated():
    data = load()
    keys = {k for k in _page_keys() if not k.endswith("_")}
    keys |= {f"sm_brain_f_{name}" for name in data["features"]}
    keys |= {f"sm_brain_s_{s['id']}" for f in data["features"].values() for s in f["structures"]}
    keys |= {f"sm_brain_s_{name}" for e in data["electrodes"].values() for name, _ in e["cortex"]}
    keys |= {f"sm_brain_role_{s['role']}" for f in data["features"].values() for s in f["structures"]}
    keys |= {f"sm_brain_ev_{level}" for level in EVIDENCE}
    keys |= {f"sm_brain_ni_{item}" for item in data["not_inferable"]}
    keys |= {f"sm_brain_r_{region.split(':')[0]}" for regions in STRUCTURE_REGIONS.values() for region in regions}
    missing = sorted(k for k in keys if k not in MESSAGES or not all(s.strip() for s in MESSAGES[k]))
    assert not missing


FORBIDDEN = ("диагноз", "патолог", "нарушен", "норма", "абнорм", "лезия",
             "diagnos", "patholog", "abnormal", "lesion", "normal range")
# These two keys state a negation ("does not assess", "not for diagnosis").
NEGATIONS = {"sm_brain_ni_dysfunction", "sm_brain_disclaimer"}


def test_no_clinical_claims_in_brain_texts():
    found = [(key, word) for key, texts in MESSAGES.items() if key.startswith("sm_brain_") and key not in NEGATIONS
             for text in texts for word in FORBIDDEN if word in text.lower()]
    assert not found


def test_epoch_hints_are_descriptive_only():
    fpz = _card("EEG Fpz-Cz", "EEG")
    pz = _card("EEG Pz-Oz", "EEG")
    sigma = {"label": "EEG Pz-Oz", "bands": {"delta": 0.2, "theta": 0.1, "alpha": 0.2, "sigma": 0.4, "beta": 0.1}}
    hints = epoch_hints(sigma, "N2", pz)
    assert {h["feature"] for h in hints} == {"spindles_fast"}
    hints = epoch_hints(sigma | {"label": "EEG Fpz-Cz"}, "N2", fpz)
    assert {h["feature"] for h in hints} == {"spindles_slow", "spindles_fast"}
    assert all(h["band"] == "sigma" and h["share"] == 40.0 for h in hints)
    assert epoch_hints({"label": "EEG Fpz-Cz", "bands": None}, "N2", fpz) == []
    structure_ids = set(STRUCTURE_REGIONS)
    assert not any(value in structure_ids for h in hints for value in h.values())
    delta = {"label": "EEG Fpz-Cz", "bands": {"delta": 0.7, "theta": 0.1, "alpha": 0.1, "sigma": 0.05, "beta": 0.05}}
    assert {h["feature"] for h in epoch_hints(delta, "N3", fpz)} == {"slow_waves"}
    assert {h["feature"] for h in epoch_hints(delta, "REM", fpz)} == {"sawtooth"}


def test_brain_panel_renders_on_a_synthetic_recording():
    from streamlit.testing.v1 import AppTest

    script = """
import streamlit as st
from types import SimpleNamespace
from hypnotrust.studio.i18n import translate
from hypnotrust.studio.signal_map import describe_channel
import hypnotrust.studio.ux.page_signal_map as page

page.ux_plot = lambda ui, fig, key, **kwargs: st.plotly_chart(fig, key=key)
ui = SimpleNamespace(t=lambda key, **values: translate("bg", key, **values))
tokens = SimpleNamespace(palette=["#2E86DE"], ink="#111111", ink_muted="#777777")
ctx = SimpleNamespace(ui=ui, tokens=tokens)
cards = [describe_channel({"label": label, "kind": kind, "fs": fs}) for label, kind, fs in
         (("EEG Fpz-Cz", "EEG", 100.0), ("EEG Pz-Oz", "EEG", 100.0), ("EOG horizontal", "EOG", 100.0),
          ("EMG submental", "EMG", 1.0))]
rows = [{"label": "EEG Fpz-Cz", "bands": {"delta": 0.7, "theta": 0.1, "alpha": 0.1, "sigma": 0.05, "beta": 0.05}},
        {"label": "EMG submental", "bands": None}]
page._brain_section(ctx, {"id": "synthetic"}, cards, rows, "N3")
for card in cards:
    for site in card["electrodes"]:
        page._electrode_hover(ui, card, site)
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception
    assert app.selectbox[0].value == "slow_waves"
    text = " ".join(m.value for m in app.markdown)
    assert "Какво не може да се заключи от този запис" in text


def test_module_reads_no_model_code():
    tree = ast.parse((ROOT / "brain_context.py").read_text(encoding="utf-8"))
    imported = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported <= {"__future__", "functools", "json", "pathlib", "re", "signal_map"}
    assert brain_context.DATA.is_file()
