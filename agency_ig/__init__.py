"""Agency IG: Integrated Gradients explainability for sociopsychological semantic markers."""

from .core import AgencyIG
from .rendering import render_ig, render_ig_raw

__version__ = "2.0.0"
__all__ = ["AgencyIG", "render_ig", "render_ig_raw"]
