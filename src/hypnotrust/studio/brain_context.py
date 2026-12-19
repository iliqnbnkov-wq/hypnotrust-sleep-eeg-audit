"""Literature background for the Signal Map: cortex under the recorded 10-20 sites and the
structures the literature links to each sleep feature.

Reference knowledge only, not a measurement: nothing here localises a source, and the
recording cannot show which structure was active. Values and sources come from
data/brain_context.json (cranio-cerebral correlation studies and sleep-physiology reviews).
Research and educational use; not clinically validated.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

from .signal_map import _CANON

DATA = Path(__file__).with_name("data") / "brain_context.json"
EVIDENCE = ("established", "probable", "disputed")
HINT_BANDS = ("delta", "sigma", "alpha")
# Where each structure sits on the schematic sagittal drawing (regions are drawn by the page).
STRUCTURE_REGIONS: dict[str, tuple[str, ...]] = {
    "neocortex_frontal": ("prefrontal",),
    "neocortex_widespread": ("prefrontal", "motor", "precuneus", "occipital"),
    "neocortex_frontocentral": ("prefrontal", "motor"),
    "cingulate_precuneus": ("cingulate", "precuneus"),
    "thalamic_reticular_nucleus": ("thalamus:TRN",),
    "prefrontal_ba9_10": ("prefrontal",),
    "mediodorsal_nucleus": ("thalamus:MD",),
    "precuneus": ("precuneus",),
    "sensorimotor_mesial_frontal_hippocampus": ("motor", "prefrontal", "hippocampus"),
    "lateral_posterior_dorsal_intralaminar": ("thalamus:LP/LD/CL",),
    "occipital_parietal_cortex": ("occipital", "precuneus"),
    "pulvinar_lgn": ("thalamus:Pulv", "thalamus:LGN"),
    "pontine_tegmentum_pgo": ("pons",),
    "pons_rem_switch": ("pons",),
    "sld_vmm_motoneurons": ("pons", "medulla"),
}
STAGE_CODES ={"Wake": "W", "W": "W", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "R", "R": "R"}


@lru_cache(maxsize=1)
def load() -> dict:
    """The validated background data."""
    data = json.loads(DATA.read_text(encoding="utf-8"))
    sources = data["sources"]
    for key, source in sources.items():
        if not (source.get("doi") or source.get("pmid")):
            raise ValueError(f"brain_context: source {key} has no DOI or PMID")
    for key in data["electrode_sources"]:
        if key not in sources:
            raise ValueError(f"brain_context: unknown source {key}")
    for name, feature in data["features"].items():
        for structure in feature["structures"]:
            if structure["evidence"] not in EVIDENCE:
                raise ValueError(f"brain_context: {name}/{structure['id']} has evidence {structure['evidence']}")
            if not structure["sources"]:
                raise ValueError(f"brain_context: {name}/{structure['id']} has no source")
            for key in structure["sources"]:
                if key not in sources:
                    raise ValueError(f"brain_context: unknown source {key}")
    return data


def source_link(key: str) -> str:
    source = load()["sources"][key]
    return f"https://doi.org/{source['doi']}" if source.get("doi") else \
        f"https://pubmed.ncbi.nlm.nih.gov/{source['pmid']}/"


def electrode_info(name: str) -> dict | None:
    """Cortex under a 10-20 site (adult averages), or None when the site is not in the data."""
    canonical = _CANON.get(str(name).upper())
    return load()["electrodes"].get(canonical) if canonical else None


def channel_key(card: dict) -> str:
    """'EEG Fpz-Cz' -> 'Fpz-Cz'; EOG and EMG channels by their kind."""
    if card["kind"] in ("EOG", "EMG"):
        return card["kind"]
    if card.get("electrodes"):
        return "-".join(card["electrodes"])
    return re.sub(r"^(EEG|EOG|EMG|ECG)\s+", "", card["label"].strip(), flags=re.I)


def features_for_channel(card: dict) -> list[str]:
    """Feature ids whose best channels include this channel."""
    key = channel_key(card)
    return [name for name, feature in load()["features"].items() if key in feature["best_channels"]]


def epoch_hints(row: dict, stage: str | None, card: dict | None = None) -> list[dict]:
    """Features compatible with the epoch's largest band among delta, sigma and alpha (descriptive only).

    ``row`` is an ``epoch_snapshot`` row with relative band powers. No detection is made and
    no threshold is applied: the hint only names features whose band matches.
    """
    bands = row.get("bands")
    if not bands:
        return []
    band = max(HINT_BANDS, key=lambda name: bands.get(name, 0.0))
    code = STAGE_CODES.get(stage or "")
    channel = channel_key(card) if card else None
    hints = []
    for name, feature in load()["features"].items():
        if not feature.get("band") or band not in feature["band"].split("_"):
            continue
        if code and code not in feature["stages"]:
            continue
        if channel and channel not in feature["best_channels"]:
            continue
        hints.append({"feature": name, "channel": row["label"], "band": band, "share": round(100 * bands[band], 1)})
    return hints
