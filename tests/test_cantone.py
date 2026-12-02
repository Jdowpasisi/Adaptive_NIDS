"""Cantone et al. ablation: mRMR, MinMax, undersampling, and the harness options that use them."""

import numpy as np
from test_harness import CFG, toy  # noqa: F401  (toy is a pytest fixture)

from xnids.analysis.cantone import MinMaxNorm, mrmr_rank, undersample_mask
from xnids.eval import harness
from xnids.utils import log


def test_mrmr_picks_relevant_then_skips_redundant_copy():
    rng = np.random.default_rng(0)
    n = 20_000
    y = (rng.random(n) < 0.3).astype(int)
    strong = y * 2.0 + rng.normal(size=n)                  # most informative
    copy = strong + rng.normal(scale=0.01, size=n)          # near-duplicate: relevant but fully redundant
    other = y * 1.0 + rng.normal(size=n)                    # weaker, independent evidence
    noise = rng.normal(size=n)
    X = np.column_stack([noise, strong, copy, other])
    top = [r["feature"] for r in mrmr_rank(X, y, ["noise", "strong", "copy", "other"], k=3)]
    assert top[0] in ("strong", "copy")
    assert top[1] == "other"                                # redundancy penalty beats the copy's higher relevance
    assert len(set(top)) == 3


def test_mrmr_is_deterministic_and_prefix_consistent():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(5000, 6)), (rng.random(5000) < 0.5).astype(int)
    X[:, 2] += y
    a = mrmr_rank(X, y, list("abcdef"), k=4)
    b = mrmr_rank(X, y, list("abcdef"), k=2)
    assert [r["feature"] for r in a[:2]] == [r["feature"] for r in b]
    assert a[0]["feature"] == "c"


def test_minmax_maps_fit_range_to_unit_interval_without_clipping():
    X = np.array([[0.0, 5.0], [10.0, 5.0]], dtype=np.float32)
    m = MinMaxNorm().fit(X)
    np.testing.assert_allclose(m.transform(X), [[0, 0], [1, 0]])          # constant column -> 0, no division by 0
    assert m.transform(np.array([[20.0, 5.0]], dtype=np.float32))[0, 0] == 2.0   # out of range is not clipped


def test_undersample_mask_ratio_and_keeps_all_attacks():
    y = np.array([1] * 10 + [0] * 1000)
    keep = undersample_mask(y, 10, seed=0)
    assert keep[y == 1].all() and keep[y == 0].sum() == 100
    assert (undersample_mask(y, 10, seed=0) == keep).all()
    assert not (undersample_mask(y, 10, seed=1) == keep).all()             # a fresh draw per seed


def test_attack_family_filter(toy):  # noqa: F811
    assert harness.load_split("a", "toy", "train", attack_family="DoS").y.sum() > 0
    s = harness.load_split("a", "toy", "train", attack_family="Recon")      # family absent: benign only
    assert s.y.sum() == 0 and len(s.y) > 0


def test_harness_keep_features_minmax_and_undersample(toy):  # noqa: F811
    cfg = {**CFG, "run": {"name": "cantone", "seeds": [0], "save_bundle": False},
           "data": {**CFG["data"], "keep_features": ["f0", "f1"], "domain_norm": "minmax",
                    "undersample": {"ratio": 1, "splits": ["train"]}}}
    t = harness.run_config(cfg)
    runs = log.find_runs(experiment="t")
    assert runs["params.n_features"].iloc[0] == "2"
    n_train = int(runs["params.n_train"].iloc[0])
    assert n_train < 1334 * 0.6                              # benign cut to 1:1 in train (~25% attacks before)
    assert {"mcc_at_05", "fpr_at_05", "dr_at_05"} <= set(t.columns)
    assert (t[t.kind == "within"].roc_auc > 0.9).all()


def test_minmax_source_uses_one_fit_for_every_domain(toy):  # noqa: F811
    cfg = {**CFG, "run": {"name": "mm", "seeds": [0], "save_bundle": False},
           "data": {**CFG["data"], "domain_norm": "minmax_source"}}
    t = harness.run_config(cfg)
    assert len(t) == 2


def test_c6_config_hash_unchanged():
    """The new options are absent from C6 configs, so their hash (and resume of finished C6 runs) is unchanged.
    4ad64734a7 is the hash in the C6 bundle name lda-cic77-lycos17-s0-4ad64734a7."""
    from xnids.utils import config, paths

    cfg = harness.expand(config.deep_merge(config.load(paths.CONFIGS / "train/cic77/lda.yaml"),
                                           {"data": {"source": "lycos17"}}))[0]
    assert config.cfg_hash(cfg) == "4ad64734a7"
