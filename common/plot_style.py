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
    # TrueType fonts in PDFs, so the report's text stays selectable and editable
    "pdf.fonttype": 42,
})


# Every figure is saved twice: a vector PDF for the report and a PNG preview. `path` names the files; its suffix is
# ignored. The PDF has no creation date, so rerunning on unchanged CSVs leaves the committed PDF byte-identical.
# Closes the figure.
def saveFigure(fig, path, dpi=150, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, **kwargs)
    # constrained layout is solved again on every draw and does not land on the same positions twice (a colorbar
    # shared by several panels shifts), so the layout of the PNG is frozen and the PDF reuses it
    fig.set_layout_engine("none")
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None}, **kwargs)
    plt.close(fig)
