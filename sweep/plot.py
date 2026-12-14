"""Vector Figure 6; positions are read from the verified tables, not hard-coded."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import NullLocator, FixedLocator
from .models import ALL, OUT, ROOT, load
from .report import read

INK, NAVY, TEAL, GOLD = "#122631", "#134f79", "#117269", "#ac470d"
GRID, GREY = "#d9e1e6", "#526877"


def draw(destination=None):
    out = Path(destination) if destination else ROOT/"figures"/"fig6.pdf"
    out.parent.mkdir(exist_ok=True, parents=True)
    rows = [r for r in read("regimes.csv") if r["experiment"] == "finite"]
    gates = [r for r in read("noise_comparison.csv") if r["experiment"] == "finite"]
    short = load(OUT/"ranking_four.json")["selected"]
    R = np.loadtxt(OUT/"design_correlation.csv", delimiter=",", skiprows=1)[:, 1:]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlepad": 8.,
                         "axes.labelsize": 8.5, "axes.edgecolor": INK, "axes.linewidth": .65,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
                         "ytick.color": INK, "xtick.labelsize": 8., "ytick.labelsize": 8.,
                         "xtick.major.width": .65, "ytick.major.width": .65,
                         "xtick.major.size": 3., "ytick.major.size": 3., "axes.axisbelow": True})
    fig = plt.figure(figsize=(6.65, 4.82))
    a = fig.add_axes([.146, .645, .345, .275])
    b = fig.add_axes([.600, .645, .378, .275])
    c = fig.add_axes([.116, .103, .256, .353])
    d = fig.add_axes([.600, .103, .378, .353])
    names = ["A  Reference", "B  Shallow", "C  Deep", "D  Conductive"]
    pos = np.arange(4)
    for ax in (a, b):
        ax.set_ylim(3.55, -.55)
        ax.grid(axis="x", lw=.5, color=GRID)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines[["top", "right", "left"]].set_visible(False)
    a.set_yticks(pos, names)
    a.set_title("(a)  Direct depth signal", loc="left")
    a.set_xscale("log")
    a.set_xlim(1e-5, 1e1)
    a.set_xticks(10.**np.arange(-5, 2, 1))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xlabel("Early share of squared distance (%)")
    b.set_title("(b)  Cost of deleting gates 1–6", loc="left")
    b.set_xlim(0, 25)
    b.set_xticks(range(0, 26, 5))
    b.set_yticks(pos, [r["regime"] for r in rows])
    b.set_xlabel("Loss of optimal power (percentage points)")
    for j, r in enumerate(rows):
        share = float(r["direct_share_percent"])
        a.hlines(j, 1e-5, share, color=NAVY, lw=1.1)
        a.plot(share, j, "o", ms=5.6, color=NAVY, mec="white", mew=.55)
        lo, hi = [float(r[k]) for k in ("drop_lower_pp", "drop_upper_pp")]
        b.hlines(j, 0, lo, lw=1.2, color=GOLD)
        b.plot(lo, j, marker="D", ms=4.6, color=GOLD, mec="white", mew=.4)
        b.hlines(j, lo, hi, color=GOLD, lw=1.5)
        b.vlines(hi, j-.100, j+.100, color=GOLD, lw=1.)
    c.set_title("(c)  Falster correlation", loc="left")
    colors = LinearSegmentedColormap.from_list("rho", [(0., "#db946b"), (1/6, "#fafbf9"),
                                                       (.53, "#6eb4ba"), (1., "#103f68")])
    norm = Normalize(-.2, 1.)
    c.set_aspect("equal")
    # Vector cells rather than an embedded raster image.
    mesh = c.pcolormesh(np.arange(21)+.5, np.arange(21)+.5, R, cmap=colors, norm=norm,
                        edgecolors="face", linewidth=.05, shading="flat", rasterized=False)
    c.set(xlim=(.5, 20.5), ylim=(20.5, .5), xlabel="Gate number", ylabel="Gate number")
    for fn in (c.set_xticks, c.set_yticks):
        fn([1, 5, 10, 15, 20])
    bar = fig.colorbar(mesh, cax=fig.add_axes([.395, .103, .014, .353]),
                       ticks=[-.2, 0., .5, 1.])
    bar.ax.tick_params(labelsize=7.5, width=.6, length=2, pad=2.)
    d.set_title("(d)  Retained gates", loc="left")
    d.set(xlim=(.35, 20.65), ylim=(3.7, -.7), xlabel="Gate number")
    d.set_yticks(pos, ["Independent", "AR(1)", "Falster", "Falster (5)"])
    d.set_xticks([1, 5, 10, 15, 20])
    d.xaxis.set_minor_locator(FixedLocator(ALL))
    d.tick_params(axis="y", length=0, pad=4)
    d.spines[["left", "right", "top"]].set_visible(False)
    d.axvspan(.5, 6.5, color="#eaf2f6", lw=0, zorder=-1)
    d.axhline(2.51, ls=":", lw=.75, color=GREY)
    kept = [sorted(set(ALL)-set(map(int, r["best_15_omitted"].split()))) for r in gates]+[short]
    for j, ids in enumerate(kept):
        omitted = sorted(set(ALL)-set(ids))
        d.scatter(omitted, [j]*len(omitted), s=8, fc="none", ec="#8da2ae", lw=.65)
        d.scatter(ids, [j]*len(ids), marker="s" if j != 3 else "D", s=21 if j != 3 else 22,
                  fc=TEAL if j != 3 else GOLD, ec="none")
    fig.savefig(out, format="pdf", bbox_inches="tight", pad_inches=.065,
                metadata={"Title": "Early-gate sensitivity and noise-dependent designs",
                          "Creator": "Matplotlib", "Author": "Hanlin Wu", "CreationDate": None})
    plt.close(fig)
    return out
