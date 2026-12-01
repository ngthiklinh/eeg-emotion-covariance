"""One style for every figure of the paper, drawn at its printed size.

Widths are the printed widths in the JNE manuscript (IOP iopjournal class: a
153 mm text block), so a figure is never scaled when it is placed and a font
size here is the size on the page. Text is sans-serif, 7 pt for body text and
never below 5.5 pt (journals set a floor of 5 pt at final size).
"""
import matplotlib

MM = 1 / 25.4
PAGE_W = 153 * MM          # full text width of iopjournal.cls
COL_W = 85 * MM            # half-page figure

BODY = 7.0                 # axis labels, titles
SMALL = 6.0                # tick labels, annotations, legends
TINY = 5.5                 # the floor: electrode names, cell labels

SANS = ["Arial", "Helvetica", "DejaVu Sans"]


def apply(**extra):
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": SANS,
        "mathtext.fontset": "dejavusans",
        "font.size": BODY,
        "axes.titlesize": BODY,
        "axes.labelsize": BODY,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "legend.frameon": False,
        "text.usetex": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.dpi": 600,
        "figure.dpi": 300,
        **extra,
    })
