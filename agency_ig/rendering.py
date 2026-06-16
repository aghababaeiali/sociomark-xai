"""Rendering utilities for IG attributions.

Provides two rendering modes:
- ``render_ig_raw``: minimal processing (sign-clip + normalize), useful for
  inspection before the grouping step.
- ``render_ig``: full pipeline as described in the paper — dependency-based
  grouping, sign filtering, below-average pruning, and normalization.

Both return an HTML string (default) or a LaTeX ``\\colorbox`` string.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.cm
import spacy

# Module-level SpaCy model (loaded once)
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


# ------------------------------------------------------------------
# Dependency-based grouping matrix
# ------------------------------------------------------------------

def _dependency_matrix(text):
    """Build a grouping matrix from SpaCy dependency parse.

    Leaf tokens that share a common parent are summed together with
    their parent, producing meaningful syntactic groups (e.g. "are not lazy").
    Conjunctions, punctuation, and space tokens are excluded from grouping.
    """
    doc = _get_nlp()(text)
    n = len(doc)
    M = np.zeros((n, n), dtype=int)
    for token in doc:
        M[token.i, token.head.i] = 1
    # Keep only leaf rows (rows that are not a head of anything)
    M[np.where(M.sum(axis=0) > 0)] = 0
    np.fill_diagonal(M, 1)
    # Keep only columns where grouping actually happens (>1 member)
    M = M[:, np.where(M.sum(axis=0) > 1)[0]]
    # Symmetric closure so grouped tokens share the summed value
    M = M @ M.T
    np.fill_diagonal(M, 1)
    # Zero out conjunctions, punctuation, spaces
    v = np.array(
        [0 if t.pos_ in ("CONJ", "CCONJ", "SCONJ", "X", "PUNCT", "SPACE") else 1 for t in doc]
    )
    M = v * (M * v).T
    return M


# ------------------------------------------------------------------
# Colorization helpers
# ------------------------------------------------------------------

def _colorize(attrs, cmap_name="PiYG"):
    """Map attribution values in [-1, 1] to hex colors."""
    norm = mpl.colors.Normalize(vmin=-1, vmax=1)
    cmap = mpl.colormaps[cmap_name]
    return [mpl.colors.rgb2hex(cmap(norm(x))) for x in attrs]


def _to_html(tokens, colors):
    return "".join(
        f"<mark style=background-color:{c}>{t} </mark>"
        for t, c in zip(tokens, colors)
    )


def _to_latex(tokens, colors):
    parts = []
    for t, c in zip(tokens, colors):
        hex6 = c[1:]  # strip leading '#'
        parts.append(f"\\colorbox[HTML]{{{hex6}}}{{{t}}}")
    return " ".join(parts)


# ------------------------------------------------------------------
# Public rendering functions
# ------------------------------------------------------------------

def render_ig_raw(text, agency, tokens, attributions, fmt="html"):
    """Render with minimal processing (no dependency grouping).

    Steps applied:
    1. Multiply by sign(agency) so positive = aligned with agency direction.
    2. Clip negatives to ``-max/2`` (limits outlier distortion).
    3. Scale by a factor of agency so colour intensity reflects agency level.
    """
    v = np.sign(agency) * np.array(attributions, dtype=float)
    v_max = v.max() if v.max() > 0 else 1.0
    v = np.clip(v, -v_max / 2, v_max)
    if v_max > 0:
        ka = 0.5
        ka = (agency + ka * np.sign(agency)) / (1 + ka)
        v = ka * v / v_max

    colors = _colorize(v)
    if fmt == "latex":
        return _to_latex(tokens, colors)
    return _to_html(tokens, colors)


def render_ig(text, agency, tokens, attributions, fmt="html"):
    """Render with full paper pipeline (dependency grouping + pruning).

    Steps applied:
    1. Multiply by sign(agency).
    2. Clip outliers.
    3. Apply dependency-matrix grouping (merges negations, leaf siblings).
    4. Zero out values with wrong sign (inconsistent with overall agency).
    5. Zero out below-average values (improves readability on long sentences).
    6. Normalize maximum to agency level (weaker agency → weaker colour).
    """
    v = np.sign(agency) * np.array(attributions, dtype=float)
    v_max = v.max() if v.max() > 0 else 1.0
    v = np.clip(v, -v_max / 2, v_max)
    v = _dependency_matrix(text) @ v
    v = np.clip(v, 0, v.max() if v.max() > 0 else 1.0)
    v[v < v.mean()] = 0
    if v.max() > 0:
        ka = 1.0
        ka = (agency + ka * np.sign(agency)) / (1 + ka)
        v = ka * v / v.max()

    colors = _colorize(v)
    if fmt == "latex":
        return _to_latex(tokens, colors)
    return _to_html(tokens, colors)
