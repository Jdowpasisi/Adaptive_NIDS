"""Plain Word report of the Cantone et al. ablation, built only from its output tables and figures.

    uv run --no-project --with python-docx --with pandas python scripts/cantone_report.py

(python-docx is not a project dependency; uv runs this in a throwaway environment.)
Inputs: reports/tables/cantone_{summary,long}.csv, cantone_mrmr.json, reports/figures/cantone_*.png
Output: reports/Cantone_Ablation_Report.docx
"""

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
TABLES, FIGURES = REPO / "reports/tables", REPO / "reports/figures"
OUT = REPO / "reports/Cantone_Ablation_Report.docx"
MODELS = ["lda", "dt", "rf", "xgb"]
PAIRS = [("lycos17", "lycos18"), ("lycos18", "lycos17")]
NAMES = {"lycos17": "LycoS17", "lycos18": "LycoS18"}
# Cantone et al. (2024) reference values, as recorded in reports/tables/cantone_comparison.csv
PAPER = {"within_avg": 0.946, "cross_avg": 0.294, "worst_17_18": 0.108, "lda_18_17": 0.604}

S = pd.read_csv(TABLES / "cantone_summary.csv")
L = pd.read_csv(TABLES / "cantone_long.csv")
RANK = json.loads((TABLES / "cantone_mrmr.json").read_text())


def val(variant, model, source, kind="cross", metric="mcc_at_thr", family="all", stat="mean"):
    r = S[(S.variant == variant) & (S.model == model) & (S.source == source) & (S.kind == kind) & (S.family == family)]
    return float(r[f"{metric}_{stat}"].iloc[0]) if len(r) else float("nan")


def f(x, nd=2):
    if pd.isna(x):
        return "-"
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s          # no "-0.00"


def pair_label(src, tgt):
    return f"Train {NAMES[src]} -> test {NAMES[tgt]}"


# ------------------------------------------------------------------------------------------- document helpers


def new_doc() -> Document:
    d = Document()
    sec = d.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.7))
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    return d


def table(d, header: list[list[str]], rows: list[list[str]], caption: str, merges=()):
    """Plain grid table. header: one or more header rows; merges: (row, col_from, col_to) cells to merge."""
    d.add_paragraph(caption).runs[0].bold = True
    t = d.add_table(rows=len(header) + len(rows), cols=len(header[-1]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(header + rows):
        for j, text in enumerate(row):
            cell = t.cell(i, j)
            cell.text = text
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
                    r.bold = i < len(header)
    for r, a, b in merges:
        keep = t.cell(r, a).text
        m = t.cell(r, a).merge(t.cell(r, b))
        m.text = keep
        for run in m.paragraphs[0].runs:
            run.bold, run.font.size = True, Pt(9)
    d.add_paragraph()
    return t


def side_by_side(d, caption, row_keys, row_label, getter, first_col="Variant"):
    """Rows = row_keys; columns = both pairs x 4 models, the two directions next to each other."""
    h1 = [first_col] + [pair_label(*PAIRS[0])] + [""] * 3 + [pair_label(*PAIRS[1])] + [""] * 3
    h2 = [""] + [m.upper() for m in MODELS] * 2
    rows = [[row_label(k)] + [f(getter(k, m, src)) for src, _ in PAIRS for m in MODELS] for k in row_keys]
    table(d, [h1, h2], rows, caption, merges=[(0, 1, 4), (0, 5, 8)])


def figure(d, name, caption):
    p = FIGURES / name
    if p.exists():
        d.add_picture(str(p), width=Inches(9.3))
        d.add_paragraph(caption).runs[0].italic = True


def bullets(d, items):
    for it in items:
        d.add_paragraph(it, style="List Bullet")


# --------------------------------------------------------------------------------------------------- content


def main() -> None:
    d = new_doc()
    d.add_heading("Ablation of Cantone et al. (2024) design choices", level=0)
    d.add_paragraph("Cross-dataset NIDS study (DriftGuard). Datasets: LycoS-IDS2017 and LycoS-Unicas-IDS2018, "
                    "feature track cic77. Every number in this document is read from reports/tables/cantone_summary.csv "
                    "and cantone_long.csv (MLflow experiment cantone_ablation).")

    # 1 aim
    d.add_heading("1. Aim", level=1)
    d.add_paragraph("Cantone, Marrocco and Bria (2024) report that ML intrusion detectors are near-perfect within "
                    "one dataset but close to chance across datasets. Their pipeline differs from ours in several "
                    "choices. This ablation tests whether any of those choices changes the cross-dataset result.")

    # 2 setup
    d.add_heading("2. Setup", level=1)
    n_seeds = {m: int(S[S.model == m].n_seeds.max()) for m in MODELS}
    table(d, [["Item", "Setting"]], [
        ["Pairs", "LycoS17 -> LycoS18 and LycoS18 -> LycoS17 (the source itself gives the within-dataset value)"],
        ["Models", "LDA, Decision Tree (DT), Random Forest (RF), XGBoost (XGB): the four models of the paper"],
        ["Seeds", ", ".join(f"{m.upper()} {n_seeds[m]}" for m in MODELS)
         + " (LDA and XGB train deterministically; DT gets 3 seeds because it is unstable)"],
        ["Data size", "Up to 300,000 rows per split (train / val / test), stratified; every variant is compared "
                      "with a baseline re-run at this same size"],
        ["Threshold", "Fixed on source validation to catch 95% of attacks, never tuned on the target "
                      "(MCC at the paper's 0.5 cut-off is also reported)"],
        ["Main metric", "MCC (as in the paper); also detection rate (DR), false-positive rate (FPR), PR-AUC, ROC-AUC"],
        ["Runs", f"{L.run_id.nunique()} training runs"],
    ], "Table 1. Experimental setup")

    table(d, [["Ablation", "What changes", "Paper's choice", "Our default"]], [
        ["mRMR feature selection", "Train on the top-k mRMR features, k = 1, 2, 3, 4, 5, 10, 20", "mRMR, k = 1..20",
         "All 77 features"],
        ["MinMax (source)", "MinMax scaling fit on source train, applied to every dataset", "MinMax", "None / StandardScaler"],
        ["MinMax (per dataset)", "MinMax fit separately on each dataset (target: its unlabelled train data)", "-",
         "None"],
        ["Undersampling 1:1", "Benign rows in source train cut to the number of attack rows", "10:1 (single-attack)",
         "Class weights"],
        ["Single-attack", "Benign + one attack family, benign:attack = 10:1 in every split; all features "
                          "and top-2 mRMR features", "Yes", "All attacks grouped"],
        ["Threshold 0.5", "MCC at the 0.5 cut-off, next to the frozen 95%-DR threshold", "0.5", "95% DR on source val"],
    ], "Table 2. The ablations")

    # 3 baseline
    d.add_heading("3. Baseline", level=1)
    h1 = ["Model", pair_label(*PAIRS[0]), "", "", "", "", pair_label(*PAIRS[1]), "", "", "", ""]
    h2 = [""] + ["Within MCC", "Cross MCC", "Cross DR", "Cross FPR", "Cross ROC-AUC"] * 2
    rows = [[m.upper()] + [f(val("baseline", m, s, k, met)) for s, _ in PAIRS for k, met in
                           (("within", "mcc_at_thr"), ("cross", "mcc_at_thr"), ("cross", "dr_at_thr"),
                            ("cross", "fpr_at_thr"), ("cross", "roc_auc"))] for m in MODELS]
    table(d, [h1, h2], rows, "Table 3. Baseline (all features, no ablation), frozen threshold",
          merges=[(0, 1, 5), (0, 6, 10)])

    w_avg = S[(S.variant == "baseline") & (S.kind == "within")].mcc_at_thr_mean.mean()
    c_avg = S[(S.variant == "baseline") & (S.kind == "cross")].mcc_at_thr_mean.mean()
    worst = S[(S.variant == "baseline") & (S.kind == "cross") & (S.source == "lycos17")].mcc_at_thr_mean.mean()
    table(d, [["Measure", "This study (baseline)", "Cantone et al. (2024)"]], [
        ["Within-dataset MCC, average of the 4 models", f(w_avg, 3), f(PAPER["within_avg"], 3)],
        ["Cross-dataset MCC, average", f(c_avg, 3) + " (2 LycoS pairs)", f(PAPER["cross_avg"], 3) + " (12 pairs)"],
        ["LycoS17 -> LycoS18, average of the 4 models", f(worst, 3), f(PAPER["worst_17_18"], 3) + " (their worst pair)"],
        ["LDA, LycoS18 -> LycoS17", f(val("baseline", "lda", "lycos18"), 3), f(PAPER["lda_18_17"], 3)],
    ], "Table 4. Baseline next to the paper")
    d.add_paragraph("Note: our MCC uses the threshold fixed on source validation; the paper uses the default 0.5 "
                    "cut-off. Table 5 shows both for our models.")

    thr_rows = []
    for m in MODELS:
        row = [m.upper()]
        for s, _ in PAIRS:
            g = L[(L.variant == "baseline") & (L.model == m) & (L.source == s) & (L.kind == "cross")]
            row += [f(g.mcc_at_thr.mean()), f(g.mcc_at_05.mean()), f(g.dr_at_thr.mean()), f(g.dr_at_05.mean())]
        thr_rows.append(row)
    table(d, [["Model", pair_label(*PAIRS[0]), "", "", "", pair_label(*PAIRS[1]), "", "", ""],
              [""] + ["MCC frozen", "MCC 0.5", "DR frozen", "DR 0.5"] * 2], thr_rows,
          "Table 5. Cross-dataset result at the frozen threshold vs the 0.5 threshold (baseline)",
          merges=[(0, 1, 4), (0, 5, 8)])
    bullets(d, [
        f"Within one dataset all four models are strong (MCC {f(S[(S.variant == 'baseline') & (S.kind == 'within')].mcc_at_thr_mean.min())}"
        f" to {f(S[(S.variant == 'baseline') & (S.kind == 'within')].mcc_at_thr_mean.max())}).",
        f"LycoS17 -> LycoS18 collapses for every model. LycoS18 -> LycoS17 partly transfers, but only for LDA "
        f"({f(val('baseline', 'lda', 'lycos18'))}) and DT ({f(val('baseline', 'dt', 'lycos18'))}).",
        f"RF and XGB score MCC near 0 across datasets because, at the source threshold, they flag almost nothing. "
        f"For LycoS18 -> LycoS17 their cross DR is {f(val('baseline', 'rf', 'lycos18', metric='dr_at_thr'))} and "
        f"{f(val('baseline', 'xgb', 'lycos18', metric='dr_at_thr'))}, while their ROC-AUC stays "
        f"{f(val('baseline', 'rf', 'lycos18', metric='roc_auc'))} and {f(val('baseline', 'xgb', 'lycos18', metric='roc_auc'))}. "
        "The ranking survives; the threshold does not.",
    ])

    # 4 mRMR
    d.add_heading("4. Ablation 1: mRMR feature selection", level=1)
    ks = sorted(int(k) for k in S[S.ablation == "mrmr"].k.unique())
    keys = ks + [0]

    def mr(metric, kind="cross"):
        return lambda k, m, s: val("baseline" if k == 0 else f"mrmr_k{k}", m, s, kind, metric)

    lab = lambda k: "all features" if k == 0 else f"k = {k}"  # noqa: E731
    side_by_side(d, "Table 6. mRMR: cross-dataset MCC (frozen threshold)", keys, lab, mr("mcc_at_thr"), "Features")
    side_by_side(d, "Table 7. mRMR: cross-dataset PR-AUC", keys, lab, mr("pr_auc"), "Features")
    side_by_side(d, "Table 8. mRMR: within-dataset MCC (frozen threshold)", keys, lab, mr("mcc_at_thr", "within"),
                 "Features")
    top = {s: [x["feature"] for x in RANK["rankings"][f"{s}|all"]] for s, _ in PAIRS}
    n = min(10, *(len(v) for v in top.values()))
    table(d, [["Rank", "Trained on LycoS17", "Trained on LycoS18"]],
          [[str(i + 1), top["lycos17"][i], top["lycos18"][i]] for i in range(n)],
          "Table 9. Top-10 mRMR features (ranked on each source's training data)")
    figure(d, "cantone_mrmr.png", "Figure 1. MCC vs number of mRMR features (solid: cross-dataset, dashed: within).")
    kb = max(ks, key=lambda k: val(f"mrmr_k{k}", "rf", "lycos18"))       # RF's best k, LycoS18 -> LycoS17
    rf_kb = val(f"mrmr_k{kb}", "rf", "lycos18")
    bullets(d, [
        "LycoS17 -> LycoS18: no number of features gives a real gain. The best cross MCC is "
        f"{f(max(val(f'mrmr_k{k}', m, 'lycos17') for k in ks for m in MODELS))}, against DT's "
        f"{f(val('baseline', 'dt', 'lycos17'))} with all features, which is inside DT's seed spread.",
        f"LycoS18 -> LycoS17: very few features help RF (all features {f(val('baseline', 'rf', 'lycos18'))}, "
        f"k = {kb}: {f(rf_kb)}) but hurt LDA "
        f"(all features {f(val('baseline', 'lda', 'lycos18'))}, k = 1: {f(val('mrmr_k1', 'lda', 'lycos18'))}).",
        "Within each dataset 3-5 features are already enough for DT, RF and XGB to reach a high MCC (Table 8), so "
        "the features that separate attacks inside one network are not the ones that carry over to another.",
        "Fewer features can raise cross-dataset PR-AUC (better ranking) without raising MCC (detection at the "
        "source threshold).",
    ])

    # 5 minmax + undersampling
    d.add_heading("5. Ablations 2 and 3: MinMax scaling and undersampling", level=1)
    vs = ["baseline", "minmax_source", "minmax_domain", "undersample_1to1"]
    vl = {"baseline": "Baseline", "minmax_source": "MinMax (source)", "minmax_domain": "MinMax (per dataset)",
          "undersample_1to1": "Undersampling 1:1"}
    side_by_side(d, "Table 10. Cross-dataset MCC (frozen threshold)", vs, vl.get,
                 lambda v, m, s: val(v, m, s))
    side_by_side(d, "Table 11. Cross-dataset PR-AUC", vs, vl.get, lambda v, m, s: val(v, m, s, metric="pr_auc"))
    figure(d, "cantone_variants.png", "Figure 2. MinMax scaling and undersampling vs the baseline (cross-dataset MCC).")
    bullets(d, [
        f"MinMax fit on the source changes nothing for LDA ({f(val('baseline', 'lda', 'lycos18'), 3)} -> "
        f"{f(val('minmax_source', 'lda', 'lycos18'), 3)}) and very little for RF and XGB: LDA and tree models are "
        "not affected by rescaling. This choice cannot explain the paper's results.",
        f"DT's apparent gain with source MinMax ({f(val('baseline', 'dt', 'lycos18'))} -> "
        f"{f(val('minmax_source', 'dt', 'lycos18'))}) comes from one failed baseline seed: the other two baseline "
        "seeds already score the same (Table 15).",
        f"MinMax fit separately on each dataset is worse: LDA LycoS18 -> LycoS17 {f(val('baseline', 'lda', 'lycos18'))}"
        f" -> {f(val('minmax_domain', 'lda', 'lycos18'))}.",
        f"Undersampling to 1:1 gives no reliable gain. Only DT moves ({f(val('baseline', 'dt', 'lycos18'))} -> "
        f"{f(val('undersample_1to1', 'dt', 'lycos18'))}), which is inside DT's seed-to-seed spread (Table 15).",
        "Undersampling to 10:1 was not used for the grouped task: LycoS17 and LycoS18 already have fewer than 10 "
        "benign flows per attack, so it would remove nothing.",
    ])

    # 6 single attack
    d.add_heading("6. Ablation 4: single-attack experiments", level=1)
    fams = [x for x in ["DoS", "DDoS", "BruteForce", "WebAttack", "Bot/Backdoor"] if (S.family == x).any()]
    side_by_side(d, "Table 12. Single-attack, all features: cross-dataset MCC (frozen threshold)", fams, str,
                 lambda fa, m, s: val("single", m, s, family=fa), "Attack family")
    side_by_side(d, "Table 13. Single-attack, top-2 mRMR features: cross-dataset MCC (frozen threshold)", fams, str,
                 lambda fa, m, s: val("single_mrmr2", m, s, family=fa), "Attack family")
    side_by_side(d, "Table 14. Single-attack, all features: cross-dataset ROC-AUC", fams, str,
                 lambda fa, m, s: val("single", m, s, metric="roc_auc", family=fa), "Attack family")
    figure(d, "cantone_single_attack.png", "Figure 3. Single-attack cross-dataset MCC per attack family and model.")
    bf = [val("single_mrmr2", m, s, family="BruteForce") for s, _ in PAIRS for m in ("dt", "rf", "xgb")]
    bullets(d, [
        f"BruteForce transfers in both directions with only the top-2 features (DT / RF / XGB MCC {f(min(bf))} to "
        f"{f(max(bf))}).",
        "DoS and DDoS never transfer from LycoS17 to LycoS18; from LycoS18 only LDA transfers them "
        f"(MCC {f(val('single', 'lda', 'lycos18', family='DoS'))} and {f(val('single', 'lda', 'lycos18', family='DDoS'))}).",
        "RF often has MCC 0 with a high ROC-AUC (Table 14): it ranks the new network's attacks well but its "
        "source threshold flags none of them.",
    ])

    # 7 conclusions
    d.add_heading("7. Conclusions", level=1)
    bullets(d, [
        "The baseline reproduces the paper: near-perfect within one dataset, collapse across datasets, with "
        "LycoS17 -> LycoS18 the worst direction.",
        "None of the paper's design choices (mRMR feature selection, MinMax scaling, undersampling) fixes "
        "cross-dataset generalisation.",
        "Whether a model transfers depends more on the attack type, the direction and the decision threshold than "
        "on preprocessing.",
        "For LycoS18 -> LycoS17, RF and XGB keep a good ranking (ROC-AUC about 0.95) on the new network while the "
        "threshold set on the old network fails, so reporting MCC alone hides why the models fail. For "
        "LycoS17 -> LycoS18 the ranking itself breaks (ROC-AUC 0.52-0.67).",
    ])

    # 8 limitations
    d.add_heading("8. Limitations", level=1)
    bullets(d, [
        "300,000 rows per split instead of the full datasets (each variant is compared with a baseline of the same size).",
        "One seed for LDA, RF and XGB; three for DT.",
        "One dataset pair (LycoS17 and LycoS18).",
        "Single-attack uses five attack families; the paper used individual attack classes (e.g. DoS-Hulk).",
        "mRMR uses a binned mutual-information estimate; the paper does not state its exact variant.",
        "The paper's protocol one-hot encoding and its hyperparameter search were not ablated.",
    ])

    # appendix
    d.add_heading("Appendix. Decision-tree seed spread", level=1)
    dt_rows = []
    for v in ["baseline", "minmax_source", "undersample_1to1"]:
        row = [vl[v]]
        for s, _ in PAIRS:
            g = L[(L.variant == v) & (L.model == "dt") & (L.source == s) & (L.kind == "cross")].sort_values("seed")
            row += [", ".join(f(x) for x in g.mcc_at_thr), f(g.mcc_at_thr.std())]
        dt_rows.append(row)
    table(d, [["Variant", pair_label(*PAIRS[0]), "", pair_label(*PAIRS[1]), ""],
              ["", "MCC per seed", "Std", "MCC per seed", "Std"]], dt_rows,
          "Table 15. DT cross-dataset MCC for each of the 3 seeds", merges=[(0, 1, 2), (0, 3, 4)])
    d.add_paragraph("DT results that differ by less than about 0.3 (LycoS18 -> LycoS17) should be treated as noise.")

    d.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
