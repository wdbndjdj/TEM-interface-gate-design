"""Vector Figure 7: held-out multi-state tests and continuous depth bands.

    python -B sweep/plot_fig7.py --check            # validate and draw in memory
    python -B sweep/plot_fig7.py --output fig7.pdf  # choose a destination

The default inputs are the archived Wave 4 CSV/JSON pairs in results/sweep.
The figure needs no inversion, forward computation, or rule fitting.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "results" / "sweep"
# Match sweep/plot.py, including embedded TrueType text and two-column width.
INK, NAVY, TEAL, GOLD = "#122631", "#134f79", "#117269", "#ac470d"
GRID, GREY = "#d9e1e6", "#526877"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "path.simplify": False,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlepad": 8.,
    "axes.labelsize": 8.5, "axes.edgecolor": INK, "axes.linewidth": .65,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
    "ytick.color": INK, "xtick.labelsize": 8., "ytick.labelsize": 8.,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 3., "ytick.major.size": 3., "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 7.5, "legend.handlelength": 1.4,
    "legend.handletextpad": .4, "legend.borderaxespad": .2,
    "axes.spines.right": False, "axes.spines.top": False,
}


METHODS = ("inv_lci_tight", "inv_lci_moderate", "inv_indep", "linear", "quadratic")
LABELS = ("Tight LCI", "Moderate LCI", "Independent Wald", "Linear", "Quadratic")
PROTOCOLS = ("fixed", "single_s1", "minimax")
GATES = ("all_20", "late_7_20")
NOISE = ("ind", "emp")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pair(folder, name, table):
    """Refuse to mix a summary with the wrong score or band table."""
    record = json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))
    path = folder / (table + ".csv")
    require(hashlib.sha256(path.read_bytes()).hexdigest() == record["csv_sha256"],
            f"Checksum mismatch for {path.name}")
    return record, path


def benchmark(folder):
    """Count held-out rejections only; calibration scores never enter the plot."""
    from collections import Counter
    meta, path = read_pair(folder, "wave4_oos_summary", "wave4_oos_calibrated")
    states = meta["state_order"]
    require([s[0] for s in states] == list("SSSSSRRR"), "Unexpected state order")
    n = meta["n_test"]
    require(n == meta["n_cal"] == 300, "Unexpected split sizes")
    seen = set()
    counts = Counter()
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["split"] == "calibration":
                continue
            g, m, s = r["gate_set"], r["method"], r["state"]
            trial = int(r["realization"])
            key = g, m, s, trial
            require(r["split"] == "test" and g in GATES and m in METHODS and s in states
                    and 1 <= trial <= n and key not in seen, "Unexpected test row")
            seen.add(key)
            score = float(r["score"])
            require(np.isfinite(score), "Non-finite test score")
            for p in PROTOCOLS:
                cut = meta["results"][g][m][p]["threshold"]
                value = int(score > cut)
                require(float(r[p + "_threshold"]) == cut and int(r[p + "_reject"]) == value,
                        "Inconsistent rejection flag or threshold")
                counts[g, m, p, s] += value
    require(len(seen) == len(GATES) * len(METHODS) * len(states) * n, "Incomplete test split")
    points = {}
    for g in GATES:
        for m in METHODS:
            for p in PROTOCOLS:
                reference = meta["results"][g][m][p]
                cells = [counts[g, m, p, s] for s in states]
                require(cells == [reference["test"][s]["count"] for s in states],
                        "CSV and JSON test counts disagree")
                pair = max(cells[:5]), min(cells[5:])
                require(pair == (reference["worst_false_alarm"]["count"],
                                 reference["worst_power"]["count"]), "Incorrect extrema")
                points[g, m, p] = tuple(100 * k / n for k in pair)
    return points


def bands(folder):
    meta, path = read_pair(folder, "wave4_depth_robust_summary", "wave4_depth_robust")
    require(meta["center_m"] == 60 and meta["rise_m"] == 2 and meta["size_ceiling"] == .05,
            "Unexpected depth experiment")
    result = {n: {"full": {}, "late": {}, "frozen": {}} for n in NOISE}
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            n, h = r["noise"], float(r["delta_z0_m"])
            require(r["study"] in ("pooled", "frozen") and 0 <= h <= 5
                    and h not in result[n]["frozen"], "Unexpected band")
            lo, hi = (float(r["full_fixed_size_" + k]) for k in ("lower", "upper"))
            require(0 <= lo <= hi <= 1, "Invalid frozen size interval")
            result[n]["frozen"][h] = 100 * lo
            if r["study"] == "pooled":
                for gates in ("full", "late"):
                    rule = meta["pooled"][n][str(h)][gates]
                    q = float(r[gates + "_Q"])
                    require(0 <= q == rule["Q"] <= rule["U"] <= 1 and
                            float(r[gates + "_size_upper"]) == rule["size_upper"] <= .05,
                            "Invalid pooled bounds")
                    result[n][gates][h] = 100 * q
    for curves in result.values():
        require(len(curves["frozen"]) == 265, "Incomplete frozen curve")
        for gates in ("full", "late"):
            require(sorted(curves[gates]) == [0, .5, 1, 2.5, 5], "Incomplete pooled curve")
    return result


def load_tables(folder):
    return benchmark(folder), bands(folder)


def draw(tables):
    """Common scales within rows. Lines connect computed widths, not interpolated bounds."""
    points, curves = tables
    fig = plt.figure(figsize=(6.32, 5.66))
    # Make room for the method names once, instead of repeating them between panels.
    upper = [fig.add_axes([x, .585, .362, .322]) for x in (.187, .625)]
    lower = [fig.add_axes([x, .091, .401, .303]) for x in (.095, .586)]
    y = np.arange(len(METHODS))
    styles = (("Fixed", "s", GOLD, -.28), ("S1 only", "D", TEAL, 0),
              ("Five states", "o", NAVY, .28))
    for j, (ax, title) in enumerate(zip(upper, ("(a)  Maximum false alarms (%)",
                                                "(b)  Minimum detections (%)"))):
        ax.set_title(title, loc="left", fontsize=9, pad=6)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(4.55, -.55)
        ax.set_yticks(y, LABELS if not j else [""] * len(y))
        ax.tick_params(axis="y", length=0, pad=5)
        ax.spines["left"].set_visible(False)
        for row in (0, 2, 4):
            ax.axhspan(row - .48, row + .48, facecolor="#f1f5f7", zorder=-2)
        ax.grid(axis="x", color=GRID, lw=.5)
        ax.axvline((5, 80)[j], color=GREY, ls=(0, (2, 2)), lw=.9, zorder=1)
        for p, (label, marker, col, offset) in zip(PROTOCOLS, styles):
            xx = [points["all_20", m, p][j] for m in METHODS]
            ax.plot(xx, y + offset, lw=0, marker=marker, mec=col, mew=.95,
                    mfc="white" if p == "single_s1" else col, ms=4.2, label=label)
    fig.legend(*upper[0].get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(.535, 1.006), columnspacing=2.4, fontsize=8)
    for j, (ax, n, title) in enumerate(zip(lower, NOISE, ("(c)  Independent errors",
                                                        "(d)  Falster correlation proxy"))):
        ax.set_title(title, loc="left", fontsize=9, pad=6)
        ax.set_xlim(-.075, 5.075)
        ax.set_ylim(0, 101)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Depth half-width Δz₀ (m)", labelpad=3)
        if not j:
            ax.set_ylabel("Probability (%)", labelpad=4)
        ax.grid(axis="y", color=GRID, lw=.5)
        for value in (5, 80):
            ax.axhline(value, color=GREY, ls=(0, (2, 2)), lw=.9, zorder=1)
        for k, label, col, marker, line in (
                ("full", "Pooled power, all gates", NAVY, "o", "-"),
                ("late", "Pooled power, late gates", TEAL, "s", "--"),
                ("frozen", "Frozen false alarms, all gates", GOLD, None, "-.")):
            xx, yy = zip(*sorted(curves[n][k].items()))
            ax.plot(xx, yy, color=col, lw=1.3, ls=line, marker=marker, ms=5.5 if k == "late" else 3.7,
                    mfc="white" if k == "late" else col, mec=col, mew=.95,
                    label=label, clip_on=False, zorder=4 if k == "full" else 3)
    fig.legend(*lower[0].get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(.5, .506), columnspacing=1.5, handlelength=2.3,
               fontsize=7.7)
    return fig



def render(tables):
    """Render before opening the destination: bad inputs never truncate a PDF."""
    with plt.rc_context(STYLE):
        fig = draw(tables)
        stream = io.BytesIO()
        try:
            fig.savefig(stream, format="pdf", bbox_inches="tight", pad_inches=.065,
                        metadata={"Title": "Held-out performance and uncertainty in reference depth",
                                  "Creator": "Matplotlib", "Author": "Hanlin Wu",
                                  "CreationDate": None})
        finally:
            plt.close(fig)
    pdf = stream.getvalue()
    if not (pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")):
        raise RuntimeError("Incomplete PDF")
    return pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output", type=Path, default=HERE.parent / "figures" / "fig7.pdf")
    parser.add_argument("--check", action="store_true", help="render in memory only")
    args = parser.parse_args()
    try:
        pdf = render(load_tables(args.input_dir))
        if args.check:
            print(f"Fig. 7: four panels, {len(pdf)} PDF bytes (not written)")
        else:
            if args.output.suffix.lower() != ".pdf":
                raise ValueError("Choose a .pdf output")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(pdf)
            print(args.output.resolve())
    except (ValueError, OSError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
