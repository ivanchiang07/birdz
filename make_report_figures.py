"""Generate the two report figures: pipeline schematic and main-results chart.

Numbers are read from committed pipeline outputs, never hardcoded, so the figures
cannot drift from the results they claim to show.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from config import SPECIES, OUTPUTS_DIR, MODELS_DIR

INK, MUTED = "#1E1B29", "#6E6A7C"
NAIVE, CORRECTED = "#C1553A", "#1B6E6A"   # naive = warning, corrected = primary
LIGHT = "#EDEFEA"


def _box(ax, x, y, w, h, text, fc="white", ec=INK, lw=1.2, fs=8.5, weight="normal", tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, weight=weight, zorder=3, linespacing=1.45)


def _arrow(ax, xy_from, xy_to, color=MUTED, lw=1.2):
    ax.add_patch(FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>", mutation_scale=11,
                                 color=color, lw=lw, zorder=1,
                                 shrinkA=2, shrinkB=2))


def schematic(path):
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Row 1 - three point sources
    _box(ax, 0.02, 0.80, 0.29, 0.13,
         "GBIF occurrences\nfocal species\n(~26k records each)", fc=LIGHT, fs=8)
    _box(ax, 0.355, 0.80, 0.29, 0.13,
         "GBIF occurrences\nall birds (Aves)\ntarget-group background", fc="#DCEAE7", fs=8)
    _box(ax, 0.69, 0.80, 0.29, 0.13,
         "Uniform random points\nnaive background", fc="#F4E5DA", fs=8)

    # Row 2 - feature join
    _box(ax, 0.10, 0.575, 0.80, 0.135,
         "Environmental feature join\n"
         "WorldClim seasonal climate composites  ·  LCMAP land cover, 1 km buffers\n"
         "11 features per point, computed identically for every point set",
         fc="white", fs=8)
    for x in (0.165, 0.50, 0.835):
        _arrow(ax, (x, 0.80), (x, 0.712))

    # Row 3 - the controlled fork
    _box(ax, 0.045, 0.315, 0.40, 0.16,
         "Model A\nRandom Forest, 300 trees\npresence  vs  naive background",
         fc="white", ec=NAIVE, lw=1.8, fs=8.5, tc=NAIVE, weight="bold")
    _box(ax, 0.555, 0.315, 0.40, 0.16,
         "Model B\nRandom Forest, 300 trees\npresence  vs  target-group background",
         fc="white", ec=CORRECTED, lw=1.8, fs=8.5, tc=CORRECTED, weight="bold")
    _arrow(ax, (0.32, 0.575), (0.245, 0.478), color=NAIVE)
    _arrow(ax, (0.68, 0.575), (0.755, 0.478), color=CORRECTED)

    ax.text(0.5, 0.527, "identical features  ·  identical algorithm  ·  identical seed",
            ha="center", va="center", fontsize=7.8, color=MUTED, style="italic")

    # Row 4 - comparison
    _box(ax, 0.155, 0.10, 0.69, 0.125,
         "Controlled comparison\n"
         "feature importance  ·  predicted-map correlation  ·  ROC-AUC / PR-AUC",
         fc=LIGHT, fs=8.5)
    _arrow(ax, (0.245, 0.315), (0.35, 0.226), color=NAIVE)
    _arrow(ax, (0.755, 0.315), (0.65, 0.226), color=CORRECTED)

    ax.text(0.5, 0.035,
            "The only difference between the two arms is which points represent \"background\".",
            ha="center", fontsize=8.2, color=INK, style="italic")

    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def results(path):
    imp = {k: pd.read_csv(f"{OUTPUTS_DIR}/feature_importance_comparison_{k}.csv")
           for k in SPECIES}
    comp = pd.read_csv(f"{MODELS_DIR}/model_comparison.csv")
    names = [SPECIES[k]["common_name"] for k in SPECIES]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.9))

    # --- Panel A: the pct_urban collapse -------------------------------------
    naive = [imp[k].loc[imp[k].feature == "pct_urban", "importance_model_a_naive"].iloc[0] * 100
             for k in SPECIES]
    corr = [imp[k].loc[imp[k].feature == "pct_urban", "importance_model_b_targetgroup"].iloc[0] * 100
            for k in SPECIES]
    x = range(len(names)); w = 0.34
    a1.bar([i - w / 2 for i in x], naive, w, label="Model A — naive background",
           color=NAIVE, edgecolor="none")
    a1.bar([i + w / 2 for i in x], corr, w, label="Model B — target-group background",
           color=CORRECTED, edgecolor="none")
    for i, (n, c) in enumerate(zip(naive, corr)):
        a1.text(i - w / 2, n + 1.1, f"{n:.1f}%", ha="center", fontsize=9, weight="bold", color=NAIVE)
        a1.text(i + w / 2, c + 1.1, f"{c:.1f}%", ha="center", fontsize=9, weight="bold", color=CORRECTED)
        a1.annotate("", xy=(i + w / 2, c + 4.2), xytext=(i - w / 2, n + 4.2),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1,
                                    connectionstyle="arc3,rad=-0.32"))
    a1.set_xticks(list(x)); a1.set_xticklabels(names, fontsize=9.5)
    a1.set_ylabel("share of total feature importance", fontsize=9)
    a1.set_title("A   Urban land cover dominates only the naive model",
                 fontsize=10, weight="bold", loc="left", color=INK, pad=10)
    a1.set_ylim(0, 62); a1.legend(fontsize=8, frameon=False, loc="upper right",
                                  bbox_to_anchor=(1.0, 1.0))

    # --- Panel B: model comparison -------------------------------------------
    order = ["Model A (RF, naive background)", "Model B (RF, target-group background)",
             "MLP (target-group background)", "Logistic Regression (target-group background)"]
    labels = ["RF\nnaive bg", "RF\ntarget-group bg", "Neural net\n(MLP)", "Logistic\nregression"]
    cols = [NAIVE, CORRECTED, "#7C8AA8", "#B0AEBA"]
    bw = 0.36
    for si, (key, nm) in enumerate(zip(SPECIES, names)):
        vals = [comp[(comp.species == nm) & (comp.model == m)].roc_auc.iloc[0] for m in order]
        pos = [i + (si - 0.5) * bw for i in range(len(order))]
        a2.bar(pos, vals, bw, color=cols, edgecolor="white", lw=0.8,
               alpha=1.0 if si == 0 else 0.62)
        for p, v in zip(pos, vals):
            a2.text(p, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.4, color=INK)
    a2.set_xticks(range(len(order)))
    a2.set_xticklabels(labels, fontsize=8.5)
    a2.set_ylabel("ROC-AUC (held-out 20%)", fontsize=9)
    a2.set_ylim(0.55, 1.06)
    a2.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    a2.set_title("B   The naive model scores highest by answering an easier question",
                 fontsize=10, weight="bold", loc="left", color=INK, pad=10)
    a2.text(0.985, 0.90, f"solid = {names[0]}   ·   pale = {names[1]}",
            transform=a2.transAxes, ha="right", fontsize=7.8, color=MUTED, style="italic")

    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8.5)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=LIGHT, lw=0.9)

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    schematic(f"{OUTPUTS_DIR}/figure1_schematic.png")
    results(f"{OUTPUTS_DIR}/figure2_main_results.png")
    print(f"wrote {OUTPUTS_DIR}/figure1_schematic.png")
    print(f"wrote {OUTPUTS_DIR}/figure2_main_results.png")
