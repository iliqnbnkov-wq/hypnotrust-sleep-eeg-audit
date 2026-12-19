"""Expert stage corrections in group review and in every report format (synthetic data only)."""

import csv
import importlib.util
import io
import json

import pytest

from hypnotrust.studio.registry import Registry
from hypnotrust.studio.report_integrity import load_report_archive
from hypnotrust.studio.review_backend import ReviewBackend
from hypnotrust.studio.review_budget import ReviewBudget
from hypnotrust.studio.review_store import group_history
from hypnotrust.studio.signal_io import synthetic_edf
from hypnotrust.studio.sleep import uncertainty_events


def _prediction(review_epochs=(2, 3), **extra):
    return {"source": "predicted", "epochs": [
        {"start": i * 30, "stage": "N2", "confidence": 0.4 if i in review_epochs else 0.9,
         "entropy": 0.9 if i in review_epochs else 0.1, "margin": 0.1 if i in review_epochs else 0.8,
         "review": i in review_epochs} for i in range(12)
    ], "model": "synthetic model", "review_cutoff": 0.5, "policy": "synthetic", "review_fraction": 0.2} | extra


@pytest.fixture
def trial(tmp_path):
    registry = Registry(tmp_path / "corrections")
    person = registry.register("SIM-CORR", "Synthetic")
    rid = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    deviation = {"channel": 0, "method": "deviation_rms", "value": 6.0, "severity": "review",
                 "threshold": {"limit": 4, "unit": "robust z", "measured": 12, "measured_unit": "µV"}}
    registry.save_analysis(rid, "deviations", {}, {}, [deviation | {"start": 200.0, "end": 210.0}])
    registry.save_analysis(rid, "staging", {}, _prediction(), uncertainty_events(_prediction()))
    backend = ReviewBackend(registry)
    return registry, backend, rid


def _groups(backend, context, lane):
    return backend.queue(context, ReviewBudget("all", 1), lane=lane, limit=50)["groups"]


def test_expert_stage_is_saved_append_only_and_only_for_stage_uncertainty(trial):
    registry, backend, rid = trial
    context = backend.context(rid)
    (uncertain,) = _groups(backend, context, "uncertainty")
    (deviation,) = _groups(backend, context, "deviation")
    assert (uncertain["start"], uncertain["end"]) == (60, 120)
    first = backend.decide(context, uncertain["id"], "interesting", expected_revision=None, corrected_stage="N3")
    history = group_history(registry, uncertain["id"])
    assert history[0]["id"] == first and history[0]["corrected_stage"] == "N3"
    for group_id, stage in ((deviation["id"], "N3"), (uncertain["id"], "N4"), (uncertain["id"], "Unknown")):
        with pytest.raises(ValueError, match="invalid_stage_correction"):
            backend.decide(context, group_id, "artifact", expected_revision=None if group_id != uncertain["id"]
                           else first, corrected_stage=stage)
    # A later decision without a stage replaces the correction (latest decision wins), and the old one is kept.
    second = backend.decide(context, uncertain["id"], "further", expected_revision=first)
    history = group_history(registry, uncertain["id"])
    assert [(row["id"], row["corrected_stage"]) for row in history] == [(second, None), (first, "N3")]


def test_report_shows_corrected_hypnogram_separately_in_every_format(trial):
    registry, backend, rid = trial
    context = backend.context(rid)
    (uncertain,) = _groups(backend, context, "uncertainty")
    revision = backend.decide(context, uncertain["id"], "interesting", expected_revision=None,
                              notes="clear spindles", corrected_stage="N3")
    context = backend.context(rid)
    prepared = backend.prepare_report(context)
    corrections = prepared["stage_corrections"]
    assert corrections["groups"] == 1 and corrections["epochs"] == 2 and corrections["changed_epochs"] == 2
    assert corrections["items"][0] | {"group": None} == {
        "group": None, "start": 60, "end": 120, "model_stages": ["N2"], "corrected_stage": "N3", "epochs": 2,
        "changed_epochs": 2, "decision": "interesting", "decision_revision": revision}
    # The model's own series is unchanged; the corrected series is a separate source.
    predicted, corrected = prepared["stages"]["predicted"], prepared["stages"]["corrected"]
    assert predicted["hypnogram"] == [[0, 360, "N2"]]
    assert corrected["hypnogram"] == [[0, 60, "N2"], [60, 120, "N3"], [120, 360, "N2"]]
    assert corrected["provenance"] == {"origin": "expert_stage_corrections", "revision": revision,
                                       "model_revision": predicted["provenance"]["revision"]}
    assert predicted["provenance"]["model"] == "synthetic model"

    exported = backend.report(context, "json", "bg")
    assert load_report_archive(exported)["stage_corrections"] == corrections
    assert "Експертните корекции на стадиите са показани отделно" in json.loads(exported)["limitations"]
    html = backend.report(context, "html", "en").decode("utf-8")
    assert "Expert stage corrections" in html and "Expert-corrected stages" in html
    assert "2 differ from the model" in html and "not evidence of model accuracy" in html
    rows = list(csv.reader(io.StringIO(backend.report(context, "csv", "en").decode("utf-8-sig"))))
    column = rows[0].index("Expert stage")
    assert any(row[column] == "N3" for row in rows[2:])
    if importlib.util.find_spec("matplotlib"):
        assert backend.report(context, "pdf", "bg", reproducible_pdf=True).startswith(b"%PDF")


def test_report_without_corrections_is_unchanged_in_shape(trial):
    registry, backend, rid = trial
    prepared = backend.prepare_report(backend.context(rid))
    assert prepared["stage_corrections"] is None and "corrected" not in prepared["stages"]


@pytest.mark.parametrize("mode,needle", [
    ("experiment_crop", "locked test: accuracy 75.9%"),
    ("lights_window", "accuracy 77.6%, kappa 0.70"),
    ("whole_record", "no accuracy figure applies"),
])
def test_report_names_the_v3_research_model_and_its_window(tmp_path, mode, needle):
    registry = Registry(tmp_path / mode)
    person = registry.register("SIM-V3", "Synthetic")
    rid = registry.import_recording(person, "synthetic.edf", synthetic_edf(), "synthetic")
    v3_input = {"mode": mode, "rule": "r", "window_s": [60, 300], "staged_epochs": 8,
                "excluded_unscored_epochs": 0, "not_staged_epochs": 4}
    registry.save_analysis(rid, "staging", {}, _prediction(model="Temporal V3 · hgb+hmm (research)",
                                                            research_only=True, v3_input=v3_input))
    backend = ReviewBackend(registry)
    context = backend.context(rid)
    provenance = backend.prepare_report(context)["stages"]["predicted"]["provenance"]
    assert provenance["research_only"] is True and provenance["v3_input"] == v3_input
    html = backend.report(context, "html", "en").decode("utf-8")
    assert "Research model: not clinically validated." in html and needle in html
    assert "Temporal V3 · hgb+hmm (research)" in html
