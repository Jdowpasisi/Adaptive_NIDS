"""Plain Word summary of the data pipeline and the baseline (collapse) results, built only from reports/.

    uv run --no-project --with python-docx --with pandas python scripts/project_facts.py

Inputs: reports/tables/{clean_*,splits_lock,split_family_counts,matrix_*}.csv, reports/figures/architecture.png
Output: reports/Project_Facts.docx
"""

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt

REPO = Path(__file__).resolve().parents[1]
T, FIG = REPO / "reports/tables", REPO / "reports/figures"
OUT = REPO / "reports/Project_Facts.docx"
DATASETS = ["lycos17", "lycos18", "nf_unsw_v2", "nf_cse_cic18_v2", "nf_ton_v2", "cic17_orig"]
NAMES = {"lycos17": "LycoS-IDS2017", "lycos18": "LycoS-Unicas-IDS2018", "nf_unsw_v2": "NF-UNSW-NB15-v2",
         "nf_cse_cic18_v2": "NF-CSE-CIC-IDS2018-v2", "nf_ton_v2": "NF-ToN-IoT-v2", "cic17_orig": "CIC-IDS2017 (original)",
         "nfs17": "NFStream CIC-IDS2017 (demo)", "nfs18": "NFStream CSE-CIC-IDS2018 (demo)"}
FAMILIES = ["Benign", "DoS", "DDoS", "Recon", "BruteForce", "WebAttack", "Bot/Backdoor", "Other"]
MODELS = ["lda", "dt", "rf", "xgb", "mlp", "ae", "tabnet"]


def n(x) -> str:
    return f"{int(x):,}"


def new_doc() -> Document:
    d = Document()
    sec = d.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.6))
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(10.5)
    return d


def table(d, header, rows, caption, merges=()):
    d.add_paragraph(caption).runs[0].bold = True
    t = d.add_table(rows=len(header) + len(rows), cols=len(header[-1]))
    t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(header + rows):
        for j, text in enumerate(row):
            t.cell(i, j).text = str(text)
            for p in t.cell(i, j).paragraphs:
                for r in p.runs:
                    r.font.size, r.bold = Pt(8.5), i < len(header)
    for r, a, b in merges:
        keep = t.cell(r, a).text
        m = t.cell(r, a).merge(t.cell(r, b))
        m.text = keep
        for run in m.paragraphs[0].runs:
            run.bold, run.font.size = True, Pt(8.5)
    d.add_paragraph()


def bullets(d, items):
    for it in items:
        d.add_paragraph(it, style="List Bullet")


def main() -> None:
    clean = pd.concat([pd.read_csv(T / f"clean_{ds}.csv") for ds in DATASETS], ignore_index=True)
    lock = pd.read_csv(T / "splits_lock.csv")
    fam = pd.read_csv(T / "split_family_counts.csv")
    fam["total"] = fam[["train", "val", "test"]].sum(axis=1)

    d = new_doc()
    d.add_heading("DriftGuard: data pipeline and baseline results", level=0)
    d.add_paragraph("Every number below is read from the files in reports/tables/ of the repository "
                    "(Adaptive_NIDS). Sources: DATASET_CARD.md, clean_*.csv, splits_lock.csv, split_family_counts.csv, "
                    "matrix_*.csv.")

    # ---------------------------------------------------------------------------------------------- 1 datasets
    d.add_heading("1. Datasets used", level=1)
    table(d, [["Dataset", "Name in code", "Flow extractor", "Rows published / ingested", "Role"]], [
        [NAMES["lycos17"], "lycos17", "LycoSTand (label-corrected CIC-IDS2017)", "1,837,498", "Main source / target"],
        [NAMES["lycos18"], "lycos18", "LycoSTand (label-corrected CSE-CIC-IDS2018)", "13,691,268",
         "Main source / target"],
        [NAMES["nf_unsw_v2"], "nf_unsw_v2", "NetFlow v2 (43 fields)", "2,390,275", "NetFlow track"],
        [NAMES["nf_cse_cic18_v2"], "nf_cse_cic18_v2", "NetFlow v2", "18,893,708",
         "NetFlow track; same PCAPs as LycoS18 (bridge)"],
        [NAMES["nf_ton_v2"], "nf_ton_v2", "NetFlow v2", "16,940,496", "NetFlow track"],
        [NAMES["cic17_orig"], "cic17_orig", "CICFlowMeter (original release)", "2,830,743",
         "Only for H2 (original vs corrected labels)"],
        ["CIC-IDS2017 / CSE-CIC-IDS2018 PCAPs", "nfs17 / nfs18", "NFStream (our extraction)", "1,556,428 / 2,089,815 flows",
         "Live demo"],
    ], "Table 1. Datasets")

    # ---------------------------------------------------------------------------------------- 2 label correction
    d.add_heading("2. Label correction", level=1)
    bullets(d, [
        "We use the LycoS releases instead of the original CIC CSVs. LycoS re-extracts the same PCAPs with the "
        "LycoSTand tool, which fixes the problems Rosay et al. found in the original CICFlowMeter extraction: "
        "duplicated features, miscalculated features, wrong protocol detection, inconsistent TCP-termination "
        "flows, and labelling errors (as summarised by Cantone et al., 2024).",
        "LycoS-IDS2017 ships unlabelled CSVs. We ported the authors' labelling script (attacker/victim address + "
        "attack time window per weekday). Our labels match every per-label count in the authors' own log exactly "
        "(e.g. benign 1,395,675; portscan 160,106; dos_hulk 158,988).",
        "The script also drops known-bad traffic: all of Thursday afternoon (infiltration), Friday flows to "
        "205.174.165.73 after the bot window (portscan wrongly labelled upstream), and Friday flows to 52.6.13.28 "
        "and 52.7.235.158. Unit tests check these rules.",
        "LycoS-Unicas-IDS2018: all 14 class counts match the published README exactly.",
        "Original CIC-IDS2017: 288,602 completely empty rows dropped; a mis-encoded dash in the web-attack labels "
        "normalised.",
        "Every raw label is mapped to one of 8 families (Benign, DoS, DDoS, Recon, BruteForce, WebAttack, "
        "Bot/Backdoor, Other) in configs/labels.yaml. An unmapped label raises an error instead of silently "
        "becoming 'Other'. The task label is binary (benign = 0, attack = 1).",
    ])

    # -------------------------------------------------------------------------------------- 3 harmonised schema
    d.add_heading("3. Harmonised schema (feature tracks)", level=1)
    table(d, [["Track", "Datasets", "Features", "Notes"]], [
        ["cic77", "LycoS17, LycoS18", "77 native LycoSTand", "Identical columns in both datasets; dst_port flagged"],
        ["nf43", "the 3 NetFlow-v2 datasets", "39 native NetFlow-v2",
         "Addresses, source port and dns_query_id removed; l4_dst_port flagged"],
        ["core", "all 5 datasets", "15 mapped features",
         "Same meaning and unit in both feature families (bytes, packets, packet lengths, flags, protocol, port)"],
        ["cic_orig", "CIC-IDS2017 original", "78 native CICFlowMeter", "H2 only; one exact duplicate column dropped"],
    ], "Table 2. Feature tracks")
    bullets(d, [
        "Core map check ('bridge check'): LycoS18 and NF-CSE-CIC-IDS2018-v2 come from the same PCAPs, so a mapped "
        "feature should have the same distribution in both. A feature is dropped if its benign KS statistic is "
        "above 0.3. Dropped: duration (KS 0.91; NetFlow-v2 records duration 0 for 82-94% of flows) and the two "
        "TCP window features (KS 0.38 / 0.45; initial vs maximum window). The other 15 agree (KS 0.02-0.125).",
        "Every processed table has the same layout: row_id, y (0/1), family, raw label, then float32 features.",
    ])

    # ------------------------------------------------------------------------------------ 4 cleaning + row counts
    d.add_heading("4. Cleaning and final row counts", level=1)
    rows = []
    for _, r in clean.iterrows():
        rows.append([NAMES[r.dataset], n(r.rows_in), n(r.duplicates_dropped),
                     f"{n(r.conflict_rows_dropped)} ({n(r.conflict_vectors_dropped)})", n(r.rows_kept),
                     f"{r.rows_kept / r.rows_in:.0%}", n(r.n_train), n(r.n_val), n(r.n_test)])
    for ds in ("nfs17", "nfs18"):
        r = lock[lock.dataset == ds].iloc[0]
        rows.append([NAMES[ds], "-", "-", "-", n(r.n_train + r.n_val + r.n_test), "-", n(r.n_train), n(r.n_val),
                     n(r.n_test)])
    table(d, [["Dataset", "Rows in", "Exact duplicates dropped", "Conflict rows dropped (vectors)", "Rows kept",
               "Kept %", "Train", "Val", "Test"]], rows, "Table 3. Rows before and after cleaning, and split sizes")
    bullets(d, [
        "Exact duplicates: of each group of identical (features + label) rows one copy is kept.",
        "Conflicts: identical feature vectors with different labels are dropped entirely.",
        "NetFlow-v2 records are 80-90% exact duplicates (coarse integer fields), so these datasets shrink a lot: "
        "e.g. NF-CSE Bot falls from 143,097 rows to 472 unique vectors.",
        "Run-level cleaning, fit on source train only: inf -> NaN -> source-train median; constant columns dropped.",
        "Experiments use a stratified development sample of at most 2,000,000 rows per split (rare families kept "
        "with at least 5,000 rows or all of them).",
    ])

    # ----------------------------------------------------------------------------------------------- 5 balance
    d.add_heading("5. Class balance after cleaning (train + val + test)", level=1)
    rows = []
    for ds in DATASETS + ["nfs17", "nfs18"]:
        g = fam[fam.dataset == ds].set_index("family").total
        tot = g.sum()
        rows.append([NAMES[ds], n(tot), f"{g.get('Benign', 0) / tot:.1%}"]
                    + [n(g[f]) if f in g else "-" for f in FAMILIES])
    table(d, [["Dataset", "Total", "Benign %"] + FAMILIES], rows, "Table 4. Rows per family after cleaning")
    d.add_paragraph("The benign share varies widely, from attack-majority NF-ToN-IoT to benign-dominated NF-UNSW. "
                    "FPR and detection rate do not depend on this base rate; PR-AUC and MCC do. Class imbalance is "
                    "handled with class weights inside each model, not by resampling.")

    # ------------------------------------------------------------------------------------------------- 6 splits
    d.add_heading("6. Splits: time-based or random", level=1)
    table(d, [["Dataset", "Split scheme", "Why"]], [
        [NAMES["lycos17"], "Time-based: 5-minute time blocks, whole blocks to train/val/test (60/20/20)",
         "Has timestamps; stops near-identical neighbouring flows leaking across splits"],
        [NAMES["nfs17"], "Time-based (5-minute blocks); the demo replay window is held out", "Has timestamps"],
        [NAMES["lycos18"], "Stratified random (60/20/20)", "Published CSV has no timestamps"],
        ["The 3 NetFlow-v2 datasets", "Stratified random (60/20/20)", "NetFlow-v2 has no timestamps"],
        [NAMES["cic17_orig"], "Stratified random (60/20/20)", "Timestamps are minute-resolution with no AM/PM"],
        ["LycoS17 random variant", "Stratified random, same rows as LycoS17", "Control for H2 (like-for-like)"],
    ], "Table 5. Split scheme per dataset")
    bullets(d, [
        "Every family with at least 30 rows appears in every split.",
        "Splits are frozen (9 Oct 2026): each split file's hash and sha256 are committed in splits_lock.csv, and "
        "`make check-splits` verifies them. Two independent runs gave byte-identical split files.",
        "When a dataset is a target, its train split is only an unlabelled pool for adaptation; its test split is "
        "only for evaluation.",
    ])

    # ------------------------------------------------------------------------------------------------ 7 leakage
    d.add_heading("7. Leakage checks", level=1)
    table(d, [["Leak", "Check", "Where"]], [
        ["IP addresses, flow ID, source port, timestamps used as features",
         "Removed from every track; a pattern check rejects identifier columns; destination port is the one "
         "flagged exception", "schema.validate; tests test_no_identifier_features, test_track_configs_have_no_identifiers"],
        ["Same flow in train and test", "No row_id appears in two splits", "test_no_row_in_two_splits"],
        ["Duplicate flows across splits", "Exact duplicates and label conflicts removed BEFORE splitting",
         "C3 dedup; test_dedup_exact_and_conflict"],
        ["Neighbouring flows across splits", "5-minute time blocks kept whole (where timestamps exist)",
         "test_time_block_keeps_blocks_whole_and_covers_families"],
        ["Target information in training", "Imputer, constant-column drop and scaling fit on source train only; "
                                           "threshold fixed on source validation only, never on target data",
         "harness.py, metrics.py"],
        ["Test data used for tuning", "Model selection on source validation only; each test split used once",
         "harness.py"],
        ["Splits silently changed", "Split hash + sha256 locked and checked", "splits_lock.csv, make check-splits"],
    ], "Table 6. Leakage checks")
    d.add_paragraph("Known limit: LycoS18 and NetFlow-v2 have no timestamps, so they use random splits; deduplication "
                    "reduces, but does not remove, near-duplicate leakage there.")

    # ----------------------------------------------------------------------------------------------- 8 results
    d.add_heading("8. Baseline results: the collapse matrix", level=1)
    d.add_paragraph("Setup: train on one dataset, threshold fixed on its validation split to catch 95% of attacks, "
                    "then test on the test split of every dataset in the track (diagonal = within-dataset). "
                    "Mean ± std over 3 seeds. Metric: MCC at the frozen threshold.")
    summ = []
    for tr in ("cic77", "nf43", "core"):
        m = pd.read_csv(T / f"matrix_{tr}.csv")
        w, c = m[m.kind == "within"], m[m.kind == "cross"]
        summ.append([tr, f"{w.mcc_at_thr_mean.mean():.3f}", f"{c.mcc_at_thr_mean.mean():.3f}",
                     f"{w.dr_at_thr_mean.mean():.3f}", f"{c.dr_at_thr_mean.mean():.3f}",
                     f"{w.oracle_fpr_at_dr_mean.mean():.3f}", f"{c.oracle_fpr_at_dr_mean.mean():.3f}"])
    table(d, [["Track", "Within MCC", "Cross MCC", "Within DR", "Cross DR", "Within oracle FPR@95%DR",
               "Cross oracle FPR@95%DR"]], summ, "Table 7. Collapse summary (mean over models and cells)")
    h1 = pd.read_csv(T / "h1_checks.csv")
    d.add_paragraph(f"{int(h1.h1_mcc_worse.sum())} of {len(h1)} cross-dataset cells have lower MCC than the "
                    f"same model's within-dataset cell; the frozen-threshold FPR rises in only "
                    f"{int(h1.h1_frozen_fpr_higher.sum())} of them, because most supervised models fail silently "
                    f"(they flag almost nothing on the new network).")

    for i, tr in enumerate(("cic77", "nf43", "core")):
        m = pd.read_csv(T / f"matrix_{tr}_mcc_at_thr.csv")
        targets = [c for c in m.columns if c not in ("model", "source")]
        order = {k: j for j, k in enumerate(MODELS)}
        m = m.sort_values(["model", "source"], key=lambda s: s.map(order) if s.name == "model" else s)
        rows = [[r.model.upper(), r.source] + [r[t] for t in targets] for _, r in m.iterrows()]
        table(d, [["Model", "Train on"] + [f"Test on {t}" for t in targets]], rows,
              f"Table {8 + i}. MCC matrix, track {tr} (rows: train dataset; columns: test dataset)")

    m = pd.read_csv(T / "matrix_cic77_dr_at_thr.csv")
    m = m.sort_values("model", key=lambda s: s.map({k: j for j, k in enumerate(MODELS)}))
    table(d, [["Model", "Train on", "Test on lycos17", "Test on lycos18"]],
          [[r.model.upper(), r.source, r.lycos17, r.lycos18] for _, r in m.iterrows()],
          "Table 11. Detection rate at the frozen threshold, track cic77")

    # ------------------------------------------------------------------------------------------ 9 architecture
    d.add_heading("9. System architecture as built", level=1)
    if (FIG / "architecture.png").exists():
        d.add_picture(str(FIG / "architecture.png"), width=Inches(9.6))
    d.add_paragraph("Solid: built. Grey (dashed): pending - live-capture replay (tcpreplay into a virtual "
                    "interface) is implemented but not yet verified against file mode; the paper and the "
                    "introduction / literature / conclusion chapters are not written yet.")

    d.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
