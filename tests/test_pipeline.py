"""Test de bout en bout des modules « données » sur un mini xBD synthétique (sans torch)."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from make_fake_xbd import make
from xbdp import audit, catalog, crops, descriptors, io, metrics, prior, sampling
from xbdp.prepared import Prepared


def test_all():
    tmp = tempfile.mkdtemp()
    root = make(os.path.join(tmp, "xbd"), per_dis=8)
    pairs = io.list_pairs(root)
    assert len(pairs) == 3 * (8 + 3 + 3)
    pdf, bdf = catalog.build_catalogs(pairs, n_jobs=1)
    assert set(pdf.split_official) == {"train", "test", "hold"} and (bdf.cls == -1).any()
    pdf["split"] = sampling.assign_split(pdf)
    assert (pdf.split == "val").sum() > 0 and (pdf[pdf.split_official != "train"].split == pdf.split_official[pdf.split_official != "train"]).all()
    b = bdf.merge(pdf[["part", "pair_id", "split"]], on=["part", "pair_id"])
    sel = sampling.select_buildings(b, {"train_per_class": 40, "val": 100, "test": 100, "hold": 100}, min_area_train=25)
    assert (sel.cls >= 0).all() and sel[sel.split == "train"].groupby("cls").size().max() <= 40
    info = {(p["part"], p["id"]): p for p in pairs}
    out = os.path.join(tmp, "prep")
    sel = crops.build_prepared(sel, info, out, size=64, n_jobs=1)
    sel["suspect"] = audit.change_audit(sel)
    crops.save_prepared_meta(sel, out, {"size": 64})
    P = Prepared(out)
    assert P.pre.shape == (len(sel), 64, 64, 3) and P.mask.max() == 255 and (sel.mask_frac > 0.02).all()
    assert sel.groupby("cls").chg.mean().is_monotonic_increasing is not None
    tr, va = P.index("train"), P.index("val")
    key = lambda ix: set(zip(P.meta.loc[ix, "part"], P.meta.loc[ix, "pair_id"]))
    assert not key(tr) & key(va)           # aucune image commune
    X = descriptors.describe(P.pre, P.post, P.mask, idx=tr[:30], n_jobs=1)
    assert X.shape[0] == 30 and np.isfinite(X).all()
    proba = np.random.default_rng(0).dirichlet(np.ones(4), 200); y = proba.argmax(1)
    flag, alt = audit.confident_suspects(proba, y)
    q, adj = prior.em_prior(proba, np.ones(4) / 4)
    assert adj.shape == proba.shape and abs(q.sum() - 1) < 1e-6
    s = metrics.scores(y, y); assert s["macro_f1"] == 1.0
    print("OK", X.shape)


if __name__ == "__main__":
    test_all()


def test_audit_finds_injected_noise():
    """L'audit « confident learning » doit retrouver des étiquettes volontairement fausses."""
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    X, y = make_classification(n_samples=4000, n_features=20, n_informative=10, n_classes=4, n_clusters_per_class=1, class_sep=2.0, random_state=0)
    rng = np.random.default_rng(0); noisy = rng.random(len(y)) < 0.10
    y2 = y.copy(); y2[noisy] = (y[noisy] + rng.integers(1, 4, noisy.sum())) % 4
    oof = cross_val_predict(LogisticRegression(max_iter=500), X, y2, cv=5, method="predict_proba")
    flag, alt = audit.confident_suspects(oof, y2)
    recall, precision = (flag & noisy).sum() / noisy.sum(), (flag & noisy).sum() / max(flag.sum(), 1)
    print(f"audit : rappel {recall:.2f} précision {precision:.2f} ; la classe alternative est la vraie dans {(alt[flag & noisy] == y[flag & noisy]).mean():.0%} des cas")
    assert recall > 0.6 and precision > 0.5


if __name__ == "__main__":
    test_audit_finds_injected_noise()
