"""Style shared by the figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paths import FIGURES  # noqa: E402

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, GREY, LINE = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.titlesize": 13,
    "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "grid.color": LINE, "grid.linewidth": 1,
    "lines.linewidth": 2, "lines.markersize": 9, "legend.frameon": False})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150, facecolor="white")
    plt.close(fig)


def image_grid(rows, titles, labels, circles, radius, notes=None):
    """rows[i][j]: image whose grey levels 0 to 1 are shown from black to white. circles[i]: (y, x) centres in row i, pixels.
    notes[i][j]: text written on the image."""
    n, m = len(rows), len(titles)
    fig, axes = plt.subplots(n, m, figsize=(2 * m + 1.3, 2 * n + 0.5), layout="constrained", squeeze=False)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0, hspace=0)
    for i, row in enumerate(rows):
        for j, image in enumerate(row):
            ax = axes[i, j]
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            for y, x in circles[i]:
                ax.add_patch(plt.Circle((x, y), radius, fill=False, ec=ORANGE, lw=2))
            if notes:
                ax.text(0.04, 0.04, notes[i][j], transform=ax.transAxes, color="white", fontsize=14, bbox=dict(fc="black", ec="none", pad=3))
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        axes[i, 0].set_ylabel(labels[i], rotation=0, ha="right", va="center", color=INK, labelpad=10)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title)
    return fig
