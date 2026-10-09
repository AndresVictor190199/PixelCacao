"""
palette.py
==========
Colormaps shared by the value figures (heatmaps).

Why it exists: up to the 16th round `plot_heatmap()` used `RdYlGn`, a
DIVERGING red-yellow-green map, to represent a MAGNITUDE. Three problems at
once:
  1. diverging for a magnitude suggests a neutral point that does not exist;
  2. red against green cannot be told apart with red-green color blindness;
  3. the text color was chosen by position on the scale, not by the real
     color of the cell, so white text fell on the light yellow center.

Rules applied here:
  - magnitude (value of an index)            -> SEQUENTIAL, one hue, light->dark
  - signed change (delta between missions)   -> DIVERGING, two opposite hues
    (blue/red) with neutral gray at zero and arms of equal length
  - the text color is decided by the LUMINANCE of the already painted cell

The blue tones are the validated reference sequential ramp (steps
100-700). The red arm was built with lightness matched to the blue at each
anchor, so that neither sign weighs more to the eye.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
WHITE = "#ffffff"

BLUE_100_700 = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
                "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
                "#0d366b"]

SEQUENTIAL = LinearSegmentedColormap.from_list("blue_sequential", BLUE_100_700)

# blue = increase, red = decrease, gray = no change. Anchors matched in
# lightness: #184f95 ~ #a8302f (dark), #86b6ef ~ #efa39b (medium).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red", ["#a8302f", "#efa39b", "#f0efec", "#86b6ef", "#184f95"])


def luminance(rgb):
    """WCAG relative luminance of an RGB color in [0, 1]."""
    c = np.asarray(rgb[:3], dtype=float)
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def text_color(rgba):
    """Dark or white ink, whichever gives MORE contrast on the painted cell."""
    L = luminance(rgba)
    contrast_black = (L + 0.05) / (luminance(to_rgb(INK)) + 0.05)
    contrast_white = 1.05 / (L + 0.05)
    return INK if contrast_black >= contrast_white else WHITE
