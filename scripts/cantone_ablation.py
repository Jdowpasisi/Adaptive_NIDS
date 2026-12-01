"""Ablation of Cantone et al. (2024) design choices on LycoS17 <-> LycoS18 (resumable).

    python scripts/cantone_ablation.py                     # rank features, run everything missing, summarise
    python scripts/cantone_ablation.py --parts mrmr,minmax  # only some ablations
    python scripts/cantone_ablation.py --models lda,dt      # only some models (e.g. the fast ones first)
    python scripts/cantone_ablation.py --summary-only       # tables and figures from finished runs

Ablations (configs/cantone_ablation.yaml), each against a baseline re-run at the same dev-subsample size:
    mrmr          train on the top-k mRMR features, k in mrmr.ks (Cantone et al. Figs. 3-4)
    minmax        MinMax scaling fit on source train ("minmax_source") or on each dataset ("minmax_domain")
    undersample   benign cut to 1:1 in source train only (10:1 would remove nothing: LycoS is already < 10:1)
    single_attack benign + one attack family, 10:1 in every split, all features and the top-2 mRMR features
The mRMR rankings are computed on source train only (reports/tables/cantone_mrmr.json, cached).

Outputs (reports/tables/): cantone_long.csv, cantone_summary.csv, cantone_deltas.csv, cantone_mrmr.json;
figures (reports/figures/): cantone_mrmr.png, cantone_variants.png, cantone_single_attack.png
"""

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from xnids.analysis.cantone import mrmr_rank
from xnids.eval import harness
from xnids.models.preprocess import Preprocessor
from xnids.utils import config, paths

LOG = logging.getLogger("cantone")
PARTS = ("baseline", "mrmr", "minmax", "undersample", "single_attack")
METRICS = ["mcc_at_thr", "mcc_at_05", "fpr_at_thr", "dr_at_thr", "pr_auc", "roc_auc", "oracle_fpr_at_dr"]
KEYS = ["ablation", "variant", "k", "family", "model", "source", "target", "kind"]
MODEL_ORDER = ["lda", "dt", "rf", "xgb"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # fixed order: lda, dt, rf, xgb
NEG, MID, POS = "#e34948", "#f0efec", "#2a78d6"                # diverging pair (MCC < 0 / 0 / > 0)


# ---------------------------------------------------------------------------------------------- mRMR rankings


def rankings(acfg: dict, families: list[str | None]) -> dict[str, list[dict]]:
    """Top max(ks) mRMR features per (source, task), computed on the source's dev-subsampled TRAIN split."""
    out_path = paths.TABLES / "cantone_mrmr.json"
    mc = acfg["mrmr"]
    params = {"track": acfg["track"], "max_rows_per_split": acfg["max_rows_per_split"], **mc}
    cached = json.loads(out_path.read_text()) if out_path.exists() else {}
    if cached.get("params") != params:
        cached = {"params": params, "rankings": {}}
    base = config.load(paths.CONFIGS / "train" / acfg["track"] / "lda.yaml")["data"]   # shared dev-subsample settings
    k = max(mc["ks"])
    for src in dict.fromkeys(s for s, _ in acfg["pairs"]):
        for fam in families:
            key = f"{src}|{fam or 'all'}"
            if key in cached["rankings"]:
                continue
            t0 = time.time()
            tr = harness.load_split(src, acfg["track"], "train", acfg["max_rows_per_split"],
                                    base.get("min_per_family", 5000), base.get("dev_seed", 0), None, fam)
            pre = Preprocessor().fit(tr.X)
            cached["rankings"][key] = mrmr_rank(pre.transform(tr.X), tr.y, pre.features_out, k, mc["n_bins"],
                                                mc["max_rows"], mc["seed"])
            LOG.info("mRMR %s: %s (%.0f s)", key, [r["feature"] for r in cached["rankings"][key][:5]],
                     time.time() - t0)
            out_path.write_text(json.dumps(cached, indent=1))
    return cached["rankings"]


# ------------------------------------------------------------------------------------------------ run plan


def variants(acfg: dict, rank: dict, src: str, parts: set[str]) -> list[tuple[dict, dict]]:
    """[(labels, data overrides)] for one source."""
    r = acfg["undersample_ratio"]
    top = [x["feature"] for x in rank[f"{src}|all"]]
    out = []
    if "baseline" in parts:
        out.append(({"ablation": "baseline", "variant": "baseline", "k": 0, "family": "all"}, {}))
    if "mrmr" in parts:
        out += [({"ablation": "mrmr", "variant": f"mrmr_k{k}", "k": k, "family": "all"},
                 {"keep_features": top[:k]}) for k in acfg["mrmr"]["ks"] if k <= len(top)]
    if "minmax" in parts:
        out += [({"ablation": "minmax", "variant": "minmax_source", "k": 0, "family": "all"},
                 {"domain_norm": "minmax_source"}),
                ({"ablation": "minmax", "variant": "minmax_domain", "k": 0, "family": "all"},
                 {"domain_norm": "minmax"})]
    if "undersample" in parts:
        rg = acfg["grouped_undersample_ratio"]
        out.append(({"ablation": "undersample", "variant": f"undersample_{rg}to1", "k": 0, "family": "all"},
                    {"undersample": {"ratio": rg, "splits": ["train"]}}))
    if "single_attack" in parts:
        k2 = acfg["single_attack_mrmr_k"]
        for fam in acfg["families"]:
            task = {"attack_family": fam, "undersample": {"ratio": r, "splits": ["train", "val", "test"]}}
            out.append(({"ablation": "single_attack", "variant": "single", "k": 0, "family": fam}, task))
            ftop = [x["feature"] for x in rank[f"{src}|{fam}"]][:k2]
            out.append(({"ablation": "single_attack", "variant": f"single_mrmr{k2}", "k": k2, "family": fam},
                        task | {"keep_features": ftop}))
    return out


def plan(acfg: dict, rank: dict, parts: set[str], models: list[str]) -> list[tuple[dict, dict, list[int]]]:
    out = []
    for src, tgt in acfg["pairs"]:
        for lab, data in variants(acfg, rank, src, parts):
            for m in models:
                base = config.load(paths.CONFIGS / "train" / acfg["track"] / f"{m}.yaml")
                c = config.deep_merge(base, {
                    "experiment": acfg["experiment"], "study": acfg["study"],
                    "run": {"name": f"{m}_{acfg['track']}_{lab['variant']}", "save_bundle": False},
                    "data": {"source": src, "targets": [tgt], "max_rows_per_split": acfg["max_rows_per_split"],
                             **data}})
                c = harness.expand(c)[0]
                c["run"]["seeds"] = acfg["models"][m]
                out.append((c, lab, acfg["models"][m]))
    return out


def run_and_collect(items: list[tuple[dict, dict, list[int]]], run: bool) -> tuple[pd.DataFrame, list[str]]:
    rows, failed, t0 = [], [], time.time()
    n = sum(len(s) for *_, s in items)
    i = 0
    for c, lab, seeds in items:
        for s in seeds:
            i += 1
            rid = harness.finished_run(c, s)
            if rid is None and run:
                LOG.info("[%d/%d, %.0f min] %s %s %s -> %s seed %d", i, n, (time.time() - t0) / 60,
                         c["model"]["name"], lab["variant"], lab["family"], c["data"]["source"], s)
                try:
                    rid = harness.run_one(c, s)["run_id"]
                except Exception as e:                       # keep the overnight run going; report at the end
                    LOG.exception("FAILED %s %s %s seed %d", c["model"]["name"], lab["variant"], lab["family"], s)
                    failed.append(f"{c['model']['name']} {lab['variant']} {lab['family']} "
                                  f"{c['data']['source']} seed {s}: {e}")
            if rid is not None:
                rows.append(harness.logged_metrics(rid).assign(**lab))
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), failed


# ---------------------------------------------------------------------------------------------- summaries


def summarise(long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    long = long.copy()
    for m in METRICS:                     # runs logged before the 0.5-threshold columns existed have none
        if m not in long:
            long[m] = np.nan
    g = long.groupby(KEYS)
    summ = (g[METRICS].mean().add_suffix("_mean").join(g[METRICS].std().add_suffix("_std"))
            .join(g["seed"].nunique().rename("n_seeds")).reset_index())
    on = ["model", "source", "target", "kind"]
    m_ = [f"{m}_mean" for m in ("mcc_at_thr", "mcc_at_05", "pr_auc", "fpr_at_thr", "dr_at_thr")]
    ref_all = summ[summ.variant == "baseline"][on + m_]
    ref_single = summ[summ.variant == "single"][on + ["family"] + m_]
    a = summ[(summ.family == "all") & (summ.variant != "baseline")].merge(ref_all, on=on, suffixes=("", "_ref"))
    b = summ[summ.variant.str.startswith("single_mrmr")].merge(ref_single, on=on + ["family"], suffixes=("", "_ref"))
    d = pd.concat([a, b], ignore_index=True)
    for m in m_:
        d[m.replace("_mean", "_delta")] = d[m] - d[f"{m}_ref"]
    return summ, d[KEYS + [c for c in d.columns if c.endswith(("_mean", "_ref", "_delta"))]]


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)


def _models(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_ORDER if (df.model == m).any()]


def plot_mrmr(summ: pd.DataFrame, pairs: list[list[str]]) -> None:
    import matplotlib.pyplot as plt

    df = summ[summ.variant.isin(["baseline"]) | (summ.ablation == "mrmr")].copy()
    if not (df.ablation == "mrmr").any():
        return
    ks = sorted(df[df.ablation == "mrmr"].k.unique())
    xpos = {k: i for i, k in enumerate(ks)} | {0: len(ks)}          # baseline (all features) at the right end
    rows = [("mcc_at_thr_mean", "MCC at the frozen\nsource threshold"), ("mcc_at_05_mean", "MCC at the 0.5\nthreshold")]
    fig, axes = plt.subplots(2, len(pairs), figsize=(4.6 * len(pairs), 6.2), squeeze=False, sharex=True, sharey=True,
                             facecolor=SURFACE, layout="constrained")
    for j, (src, tgt) in enumerate(pairs):
        for i, (col, ylab) in enumerate(rows):
            ax = axes[i, j]
            _style(ax)
            ax.axhline(0, color=AXIS, lw=1)
            g = df[df.source == src]
            for mi, m in enumerate(_models(g)):
                for kind, ls, lw, alpha in (("cross", "-", 2, 1.0), ("within", (0, (3, 2)), 1.2, 0.55)):
                    gg = g[(g.model == m) & (g.kind == kind)].assign(x=lambda t: t.k.map(xpos)).sort_values("x")
                    ax.plot(gg.x, gg[col], color=SLOTS[mi], ls=ls, lw=lw, alpha=alpha, marker="o", ms=4.5,
                            markeredgecolor=SURFACE, markeredgewidth=1.5,
                            label=f"{m.upper()} {'cross' if kind == 'cross' else 'within'}")
                    if kind == "cross" and len(gg):
                        ax.annotate(m.upper(), (gg.x.iloc[-1], gg[col].iloc[-1]), xytext=(5, 0),
                                    textcoords="offset points", fontsize=7, color=INK2, va="center")
            ax.set_xticks(list(xpos.values()), [str(k) for k in ks] + ["all"])
            if i == 0:
                ax.set_title(f"train {src} → test {tgt}", fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8, color=INK2)
            if i == 1:
                ax.set_xlabel("number of mRMR features (k)", fontsize=8, color=INK2)
    handles = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles), loc="outside lower center", ncol=4, frameon=False,
               fontsize=7.5, labelcolor=INK2)
    fig.suptitle("mRMR feature selection: cross-dataset MCC (solid) vs within-dataset (dashed)", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.savefig(paths.FIGURES / "cantone_mrmr.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_variants(summ: pd.DataFrame, pairs: list[list[str]]) -> None:
    import matplotlib.pyplot as plt

    order = [v for v in ("baseline", "minmax_source", "minmax_domain") if (summ.variant == v).any()]
    order += sorted(v for v in summ.variant.unique() if str(v).startswith("undersample"))
    df = summ[summ.variant.isin(order) & (summ.kind == "cross")]
    if len(order) < 2:
        return
    models = _models(df)
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.8 * len(pairs), 3.6), squeeze=False, sharey=True,
                             facecolor=SURFACE, layout="constrained")
    w = 0.8 / len(models)
    for j, (src, tgt) in enumerate(pairs):
        ax = axes[0, j]
        _style(ax)
        ax.axhline(0, color=AXIS, lw=1)
        g = df[df.source == src]
        for mi, m in enumerate(models):
            vals = [g[(g.model == m) & (g.variant == v)].mcc_at_thr_mean.mean() for v in order]
            xs = np.arange(len(order)) + (mi - (len(models) - 1) / 2) * w
            ax.bar(xs, vals, width=w - 0.03, color=SLOTS[mi], label=m.upper(), edgecolor=SURFACE, linewidth=1)
            for x, v in zip(xs, vals, strict=True):
                if np.isfinite(v) and abs(v) >= 0.005:      # a bar at ~0 has no height to label; the axis line shows it
                    ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 2 if v >= 0 else -9), textcoords="offset points",
                                ha="center", fontsize=5.8, color=INK2)
        ax.set_xticks(range(len(order)), [v.replace("_", "\n") for v in order], fontsize=7.5)
        ax.set_title(f"train {src} → test {tgt}", fontsize=9, color=INK, loc="left")
        if j == 0:
            ax.set_ylabel("cross-dataset MCC\n(frozen source threshold)", fontsize=8, color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=len(models), frameon=False, fontsize=7.5, labelcolor=INK2)
    fig.suptitle("MinMax scaling and benign undersampling vs the baseline", x=0.01, ha="left", fontsize=10,
                 color=INK)
    fig.savefig(paths.FIGURES / "cantone_variants.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_single(summ: pd.DataFrame, pairs: list[list[str]], families: list[str]) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    df = summ[(summ.ablation == "single_attack") & (summ.kind == "cross")]
    if df.empty:
        return
    cmap = LinearSegmentedColormap.from_list("div", [NEG, MID, POS])
    cmap.set_bad(GRID)                                          # a missing cell must not read as MCC 0
    vs = list(dict.fromkeys(df.sort_values("k").variant))
    models = _models(df)
    fams = [f for f in families if (df.family == f).any()]
    fig, axes = plt.subplots(len(vs), len(pairs), figsize=(3.9 * len(pairs), 2.6 * len(vs) + 0.6), squeeze=False,
                             facecolor=SURFACE, layout="constrained")
    for i, v in enumerate(vs):
        for j, (src, tgt) in enumerate(pairs):
            ax = axes[i, j]
            g = df[(df.variant == v) & (df.source == src)]
            mat = np.array([[g[(g.family == f) & (g.model == m)].mcc_at_thr_mean.mean() for m in models]
                            for f in fams])
            im = ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
            for (r, c), val in np.ndenumerate(mat):
                if np.isfinite(val):
                    ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                            color=SURFACE if abs(val) > 0.6 else INK)
            ax.set_xticks(range(len(models)), [m.upper() for m in models], fontsize=7.5, color=INK2)
            ax.set_yticks(range(len(fams)), fams, fontsize=7.5, color=INK2)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            feats = "all features" if v == "single" else f"top-{v.removeprefix('single_mrmr')} mRMR features"
            ax.set_title(f"{src} → {tgt}, {feats}", fontsize=8.5, color=INK, loc="left")
    cb = fig.colorbar(im, ax=axes, shrink=0.7, label="cross-dataset MCC")
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)
    fig.suptitle("Single-attack experiments (benign : attack = 10 : 1)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.savefig(paths.FIGURES / "cantone_single_attack.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cantone_ablation.yaml")
    ap.add_argument("--parts", default=",".join(PARTS), help=f"comma list of {PARTS}")
    ap.add_argument("--models", default=None, help="comma list (default: every model in the config)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("mlflow", "alembic", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    acfg = config.load(args.config)
    parts = set(args.parts.split(",")) - {""}
    if parts - set(PARTS):
        raise SystemExit(f"unknown parts {sorted(parts - set(PARTS))}; choose from {PARTS}")
    models = args.models.split(",") if args.models else list(acfg["models"])
    rank = rankings(acfg, [None, *acfg["families"]])
    long, failed = run_and_collect(plan(acfg, rank, set(PARTS) if args.summary_only else parts, models),
                                   run=not args.summary_only)
    if long.empty:
        print("no finished Cantone-ablation runs yet")
        return
    long.to_csv(paths.TABLES / "cantone_long.csv", index=False)
    summ, deltas = summarise(long)
    summ.to_csv(paths.TABLES / "cantone_summary.csv", index=False)
    deltas.to_csv(paths.TABLES / "cantone_deltas.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    plot_mrmr(summ, acfg["pairs"])
    plot_variants(summ, acfg["pairs"])
    plot_single(summ, acfg["pairs"], acfg["families"])
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 300):
        cross = summ[summ.kind == "cross"]
        for metric in ("mcc_at_thr_mean", "mcc_at_05_mean", "pr_auc_mean"):
            print(f"\n=== cross-dataset {metric.removesuffix('_mean')} (family = all)")
            print(cross[cross.family == "all"].pivot_table(index=["source", "variant"], columns="model",
                                                           values=metric).round(3).to_string())
        print("\n=== single-attack cross-dataset MCC at the frozen threshold")
        print(cross[cross.ablation == "single_attack"].pivot_table(
            index=["source", "family"], columns=["variant", "model"], values="mcc_at_thr_mean").round(3).to_string())
    print(f"\nruns collected: {long.run_id.nunique()}")
    if failed:
        print(f"\n{len(failed)} run(s) FAILED:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
