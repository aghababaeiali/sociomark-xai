# Agency IG

**Integrated Gradients explainability for sociopsychological semantic markers.**

This repository accompanies the paper:

> _Application of Integrated Gradients Explainability to Sociopsychological Semantic Markers_
> — A. Aghababaei, J. Nikadon, M. Formanowicz, M.L. Bettinsoli, C. Cervone, C. Suitner, T. Erseghe

The tool uses BERTAgent (a RoBERTa-based agency predictor) together with the Integrated Gradients method to produce word-level attribution maps, revealing which words drive the agency classification.

## What the rendering pipeline does

The raw IG output from RoBERTa sub-word tokens goes through several steps to become human-readable:

1. **RoBERTa → SpaCy mapping** — Sub-word tokens (e.g. `unm`, `ot`, `ivated`) are merged into whole words by aligning with SpaCy tokenization; their attribution values are summed.

2. **Dependency-based grouping** — Leaf tokens sharing a common syntactic parent are grouped and their attributions summed. This naturally handles negations (e.g. _"not lazy"_ becomes a single unit) and phrasal verbs (e.g. _"shut down"_).

3. **Sign filtering** — Attribution values whose sign is inconsistent with the overall agency direction are set to zero, removing visual noise.

4. **Below-average pruning** — Values below the sentence mean are zeroed to improve readability on longer texts.

5. **Normalization** — The maximum attribution is scaled to the actual agency value _F(x)_, so weaker agency is rendered with weaker colours.

## Installation

```bash
git clone https://github.com/ali-abbi/agency-ig.git
cd agency-ig
pip install -e .
python -m spacy download en_core_web_sm
```

## Quick start

```python
from agency_ig import AgencyIG, render_ig
from IPython.display import HTML

sentences = [
    "This person is far from being lazy.",
    "If we all work together, we can make a difference!",
]

ai = AgencyIG()
df = ai.extract_ig(sentences)

for _, row in df.iterrows():
    html = render_ig(row["text"], row["agency"], row["tokens"], row["attributions"])
    display(HTML(html))
```

For LaTeX output:

```python
tex = render_ig(row["text"], row["agency"], row["tokens"], row["attributions"], fmt="latex")
print(tex)
```

## Repository structure

```
agency-ig/
├── agency_ig/
│   ├── __init__.py        # Package exports
│   ├── core.py            # AgencyIG class (IG extraction)
│   └── rendering.py       # Visualisation (HTML / LaTeX)
├── notebooks/
│   └── demo.ipynb         # Usage demo
├── tests/
│   └── test_rendering.py  # Smoke tests
├── images/                # README images
├── pyproject.toml         # Package metadata & dependencies
├── requirements.txt       # Flat dependency list
├── LICENSE                # MIT
└── README.md
```

## Running tests

```bash
pip install pytest
pytest tests/
```

## Citation

```bibtex
@article{aghababaei2025agency,
  author  = {Aghababaei, Ali and Nikadon, Jan and Formanowicz, Magdalena
             and Bettinsoli, Maria Laura and Cervone, Carmen
             and Suitner, Caterina and Erseghe, Tomaso},
  title   = {Application of Integrated Gradients Explainability
             to Sociopsychological Semantic Markers},
  year    = {2025},
  note    = {Submitted to IEEE Trans. on Computational Social Systems}
}
```

## Contact

Ali Aghababaei — [ali.aghababaei96@gmail.com](mailto:ali.aghababaei96@gmail.com)
