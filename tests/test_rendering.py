"""Smoke tests for agency_ig (no GPU required, no model download)."""

import numpy as np
import pytest

from agency_ig.rendering import (
    _colorize,
    _dependency_matrix,
    _to_html,
    _to_latex,
    render_ig,
    render_ig_raw,
)


def test_colorize_length():
    colors = _colorize(np.array([0.0, 0.5, -0.5, 1.0]))
    assert len(colors) == 4
    assert all(c.startswith("#") for c in colors)


def test_html_output():
    html = _to_html(["hello", "world"], ["#ff0000", "#00ff00"])
    assert "<mark" in html
    assert "hello" in html


def test_latex_output():
    tex = _to_latex(["hello", "world"], ["#ff0000", "#00ff00"])
    assert "\\colorbox" in tex
    assert "hello" in tex


def test_dependency_matrix_shape():
    M = _dependency_matrix("These people are not lazy.")
    assert M.shape[0] == M.shape[1]


def test_render_ig_raw_returns_string():
    tokens = ["I", "'m", "motivated", "."]
    attrs = np.array([0.01, 0.02, 0.5, 0.0])
    result = render_ig_raw("I'm motivated.", 0.6, tokens, attrs)
    assert isinstance(result, str)
    assert "motivated" in result


def test_render_ig_returns_string():
    tokens = ["I", "'m", "motivated", "."]
    attrs = np.array([0.01, 0.02, 0.5, 0.0])
    result = render_ig("I'm motivated.", 0.6, tokens, attrs)
    assert isinstance(result, str)


def test_render_ig_latex():
    tokens = ["I", "'m", "motivated", "."]
    attrs = np.array([0.01, 0.02, 0.5, 0.0])
    result = render_ig("I'm motivated.", 0.6, tokens, attrs, fmt="latex")
    assert "\\colorbox" in result
