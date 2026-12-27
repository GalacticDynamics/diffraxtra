"""Turn a matplotlib figure into an SVG that follows the page's colour scheme.

The tutorials' hidden figure blocks run this while the docs build.
"""

import html
import io
from typing import Any

from matplotlib.legend import Legend


def to_svg(fig: Any, alt: str, /) -> str:
    """Return ``fig`` as inline SVG, with black as the page's text colour."""
    # A legend's box is white, which hides its text on a dark page.
    for legend in fig.findobj(Legend):
        legend.set_frame_on(False)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", bbox_inches="tight", transparent=True)
    svg = buffer.getvalue()
    svg = svg[svg.index("<svg") :].replace("#000000", "currentColor")
    # Text has no fill of its own, so it takes the one set here.
    attrs = f'role="img" aria-label="{html.escape(alt)}" fill="currentColor"'
    return svg.replace("<svg", f"<svg {attrs}", 1)
