"""The cached Plotly template gives the same figure as the named one and is never mutated."""

import json

import plotly.graph_objects as go
import plotly.io as pio
import pytest

from hypnotrust.studio.ux.tokens import DARK_TOKENS as DARK, LIGHT_TOKENS as LIGHT, _plot_template, ux_plot_layout


@pytest.mark.parametrize("tokens,name", [(DARK, "plotly_dark"), (LIGHT, "plotly_white")])
def test_cached_template_matches_named_template(tokens, name):
    before = json.dumps(pio.templates[name].to_plotly_json(), sort_keys=True)
    cached = ux_plot_layout(go.Figure(go.Scatter(x=[0, 1], y=[1, 2])), "s", "uV", tokens=tokens)
    reference = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]))
    ux_plot_layout(reference, "s", "uV", tokens=tokens)
    reference.update_layout(template=name)  # the pre-change behaviour
    ux_plot_layout(cached, "s", "uV", tokens=tokens)  # second use of the cache
    assert cached.to_plotly_json() == reference.to_plotly_json()
    assert _plot_template(name) is _plot_template(name)
    assert json.dumps(pio.templates[name].to_plotly_json(), sort_keys=True) == before
