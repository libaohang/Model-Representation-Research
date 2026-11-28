# One look for every figure in the project: importing this module sets matplotlib's defaults
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"

# fixed categorical order: color follows the series, markers back it up
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

SEQUENTIAL_STOPS = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
SEQUENTIAL = LinearSegmentedColormap.from_list("sequentialBlue", SEQUENTIAL_STOPS)
# for values that can be negative: blue below zero, gray at zero, red above
DIVERGING = LinearSegmentedColormap.from_list("divergingBlueRed", ["#1c5cab", "#86b6ef", "#f0efec", "#ec8a8a", "#b02a2a"])

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "text.color": INK,
    "axes.labelcolor": SECONDARY_INK,
    "axes.edgecolor": AXIS,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "grid.color": GRIDLINE,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
