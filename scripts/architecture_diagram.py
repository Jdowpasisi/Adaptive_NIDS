"""System architecture as built: built modules solid, pending ones grey (reports/figures/architecture.png).

    python scripts/architecture_diagram.py            # report figure (3:2, light background)
    python scripts/architecture_diagram.py --slide    # 16:9, transparent: architecture_slide_{light,dark}.png

Status is set by hand in BOXES below; update it when a module changes state.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from xnids.utils import paths  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BUILT, PENDING_FILL = "#2a78d6", "#f0efec"
W, H = 15.5, 7.6                                    # box size in canvas units (canvas 100 x 66)
XS = [11.5, 29.2, 46.9, 64.6, 82.3]                 # left edge of the 5 columns
BANDS = {"Data pipeline": 55, "Measurement": 42, "Drift and\nadaptation": 29, "Live system": 16,
         "Cross-cutting": 3}

# (band, column, title, detail, built?)
BOXES = {
    "raw": ("Data pipeline", 0, "Raw data", "6 flow datasets\n+ CIC PCAPs", True),
    "c1": ("Data pipeline", 1, "C1 Ingest", "checksums,\nCSV -> Parquet", True),
    "c2": ("Data pipeline", 2, "C2 Schema & tracks", "cic77 · nf43 · core\n8 label families", True),
    "c3": ("Data pipeline", 3, "C3 Clean & split", "dedup, conflict removal,\nfrozen splits", True),
    "card": ("Data pipeline", 4, "Dataset card", "sources, counts,\nconfounds", True),
    "c5": ("Measurement", 0, "C5 Train/eval harness", "7 models, threshold\nfrozen on source val", True),
    "c6": ("Measurement", 1, "C6 Results matrix", "within vs cross\n(H1, H2)", True),
    "c7": ("Measurement", 2, "C7 Decomposition", "feature ablation (H3)\ntime drift (H4)", True),
    "c4": ("Measurement", 3, "C4 Adversarial valid.", "domain AUC,\nlab-telling features", True),
    "cant": ("Measurement", 4, "Cantone ablation", "mRMR · MinMax ·\nundersampling · single-attack", True),
    "c8": ("Drift and\nadaptation", 0, "C8 Drift monitor", "KS · MMD · ADWIN,\nexplanations (H5)", True),
    "c9": ("Drift and\nadaptation", 1, "C9 Adapters", "scaling · AdaBN · Tent\nCORAL · DANN · few-shot", True),
    "c10": ("Drift and\nadaptation", 2, "C10 Adaptation logs", "every adapter x\nevery drift window", True),
    "c11": ("Drift and\nadaptation", 3, "C11 Adapter selector", "picks an adapter\nor 'wait'", True),
    "c12": ("Drift and\nadaptation", 4, "C12 Reptile", "meta-learning (H6)", True),
    "c13": ("Live system", 0, "C13 Demo data", "NFStream flows\nfrom PCAPs", True),
    "c15": ("Live system", 1, "C15 Replay runner", "file mode,\nlive drift monitor", True),
    "c14": ("Live system", 2, "C14 Detector API", "active / candidate,\ngates, audit log", True),
    "c16": ("Live system", 3, "C16 Dashboard", "drift alert ->\nhuman approval", True),
    "c17": ("Live system", 4, "C17 Poisoning test", "attacks on the\nadapter, guards (H7)", True),
    "mlf": ("Cross-cutting", 0, "MLflow tracking", "config hash + git\ncommit on every run", True),
    "test": ("Cross-cutting", 1, "Tests & checks", "unit tests,\nsplit lock check", True),
    "c18": ("Cross-cutting", 2, "C18 Reports", "results report,\nmodel cards", True),
    "live": ("Cross-cutting", 3, "Live-capture replay", "tcpreplay -> veth:\nnot yet verified", False),
    "paper": ("Cross-cutting", 4, "Paper & final report", "intro, literature,\nconclusion chapters", False),
}

# (from, to, side) arrows; side = "h" (same row) or "v" (between rows)
ARROWS = [("raw", "c1"), ("c1", "c2"), ("c2", "c3"), ("c5", "c6"), ("c6", "c7"), ("c4", "c7"),
          ("c8", "c9"), ("c9", "c10"), ("c10", "c11"), ("c12", "c11"), ("c13", "c15"), ("c15", "c14"),
          ("c14", "c16"), ("c5", "c8"), ("c9", "c14"), ("c11", "c14"), ("c8", "c15")]


SLIDE_BANDS = {"Data pipeline": 47, "Measurement": 36.5, "Drift and\nadaptation": 26, "Live system": 15.5,
               "Cross-cutting": 5}                   # tighter rows for the 16:9 slide version


def geom(key):
    band, col, *_ = BOXES[key]
    return XS[col], BANDS[band]


def draw_box(ax, key):
    band, col, title, detail, built = BOXES[key]
    x, y = geom(key)
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=BUILT if built else PENDING_FILL, ec=BUILT if built else MUTED,
                                lw=1.0, ls="-" if built else (0, (3, 2))))
    tc = SURFACE if built else INK2
    ax.text(x + W / 2, y + H - 1.9, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=tc)
    ax.text(x + W / 2, y + H / 2 - 1.3, detail, ha="center", va="center", fontsize=7, color=tc, linespacing=1.25)


def arrow(ax, a, b, ink):
    (xa, ya), (xb, yb) = geom(a), geom(b)
    if ya == yb:                                     # same row: side to side
        start = (xa + W, ya + H / 2) if xb > xa else (xa, ya + H / 2)
        end = (xb, yb + H / 2) if xb > xa else (xb + W, yb + H / 2)
    else:                                            # next row down: bottom to top
        start, end = (xa + W / 2, ya), (xb + W / 2, yb + H)
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 1.1,
                                                      "shrinkA": 1, "shrinkB": 1, "mutation_scale": 9})


def elbow(ax, a, b, y_mid, ink):
    """bottom of a -> down to y_mid -> across -> down to the top of b (C3 -> C5 crosses the row)."""
    (xa, ya), (xb, yb) = geom(a), geom(b)
    x0, x1 = xa + W / 2, xb + W / 2
    ax.plot([x0, x0, x1], [ya, y_mid, y_mid], color=ink, lw=1.1, solid_capstyle="butt")
    ax.annotate("", xy=(x1, yb + H), xytext=(x1, y_mid), arrowprops={"arrowstyle": "-|>", "color": ink,
                                                                     "lw": 1.1, "shrinkA": 0, "shrinkB": 1,
                                                                     "mutation_scale": 9})


def draw(out, figsize, ylim, title_y, ink, ink_title, rule, background) -> None:
    """ink: band labels, arrows, legend text; background None = transparent."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_alpha(0 if background is None else 1)
    if background is not None:
        fig.patch.set_facecolor(background)
    ax.set_facecolor("none")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, ylim)
    ax.axis("off")
    for name, y in BANDS.items():
        ax.text(1, y + H / 2, name, ha="left", va="center", fontsize=9.5, color=ink, fontweight="bold")
        ax.plot([1, 99], [y - 2.6, y - 2.6], color=rule, lw=0.8)
    for k in BOXES:
        draw_box(ax, k)
    for a, b in ARROWS:
        arrow(ax, a, b, ink)
    elbow(ax, "c3", "c5", BANDS["Measurement"] + H + 1.7, ink)
    ax.text(1, title_y, "DriftGuard: system architecture as built", fontsize=14, color=ink_title,
            fontweight="bold", va="center")
    for i, (lab, built) in enumerate((("Built", True), ("Pending", False))):
        x = 74 + i * 13
        ax.add_patch(FancyBboxPatch((x, title_y - 1.2), 2.6, 2.4, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc=BUILT if built else PENDING_FILL, ec=BUILT if built else MUTED,
                                    lw=1.0, ls="-" if built else (0, (3, 2))))
        ax.text(x + 3.4, title_y, lab, fontsize=9.5, color=ink, va="center")
    fig.savefig(out, dpi=170, transparent=background is None,
                **({} if background is None else {"facecolor": background, "bbox_inches": "tight"}))
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", action="store_true", help="16:9 transparent versions for light and dark slides")
    args = ap.parse_args()
    if not args.slide:
        draw(paths.FIGURES / "architecture.png", (16, 10.6), 72, 70, INK2, INK, GRID, SURFACE)
        return
    BANDS.update(SLIDE_BANDS)
    for name, ink, ink_title, rule in (("light", INK2, INK, GRID), ("dark", "#e1e0d9", "#fcfcfb", "#52514e")):
        draw(paths.FIGURES / f"architecture_slide_{name}.png", (16, 9), 61, 58.6, ink, ink_title, rule, None)


if __name__ == "__main__":
    main()
