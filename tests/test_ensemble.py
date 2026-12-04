"""Tests numpy purs : ensembles, calibration, recherche d'images, métriques, journal d'expériences (aucun torch requis)."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from xbdp import ensemble, experiment, metrics, retrieval


def _fake_probs(n=3000, seed=0, noise=1.2, bias=0.0):
    rng = np.random.default_rng(seed)
    y = rng.choice(4, n, p=[.6, .15, .15, .1])
    z = rng.normal(0, noise, (n, 4)); z[np.arange(n), y] += 1.6 + bias
    return y, ensemble.softmax(z)


def test_families_and_mean():
    P = {"vitS_s42": 0, "vitS_s7": 1, "vitB_s42": 2, "dino_probe": 3}
    assert ensemble.family_of("vitS_s42") == "vitS" and ensemble.family_of("dino_probe") == "dino_probe"
    assert ensemble.group_families(P) == {"vitS": ["vitS_s42", "vitS_s7"]}        # vitB n'a qu'une graine : pas de famille


def test_ensemble_beats_members_and_greedy_cv():
    y, p1 = _fake_probs(seed=1); _, p2 = _fake_probs(seed=1)                      # même y (même graine), bruits différents
    rng = np.random.default_rng(5)
    def noisy(seed):
        r = np.random.default_rng(seed); z = r.normal(0, 1.2, (len(y), 4)); z[np.arange(len(y)), y] += 1.6; return ensemble.softmax(z)
    P = {f"m_s{i}": noisy(10 + i) for i in range(4)}
    f1 = lambda p: metrics.scores(y, p.argmax(1))["macro_f1"]
    avg = ensemble.mean_probs(list(P.values()))
    assert f1(avg) > max(f1(p) for p in P.values())                               # la moyenne de modèles indépendants fait mieux
    w, sc = ensemble.greedy_ensemble(P, y); assert abs(sum(w.values()) - 1) < 1e-9 and sc >= min(f1(p) for p in P.values())
    groups = np.repeat(np.arange(len(y) // 10), 10)[: len(y)]
    cv = ensemble.cv_greedy_score(P, y, groups, k=4); assert 0.3 < cv < 1.0


def test_temperature_and_ece():
    y, p = _fake_probs(seed=2)
    over = ensemble.apply_temperature(p, 0.4)                                     # modèle sur-confiant
    T = ensemble.fit_temperature(over, y); assert T > 1.5
    assert metrics.ece(ensemble.apply_temperature(over, T), y) < metrics.ece(over, y)


def test_stacker_and_paired_bootstrap():
    y, a = _fake_probs(seed=3, noise=1.0); _, b = _fake_probs(seed=3, noise=1.6)
    groups = np.repeat(np.arange(len(y) // 6), 6)[: len(y)]
    meta, names, oof = ensemble.fit_stacker({"a": a, "b": b}, y, groups); assert oof.shape == (len(y), 4)
    assert ensemble.stacker_predict(meta, names, {"a": a, "b": b}).shape == (len(y), 4)
    r = metrics.paired_bootstrap(y, a.argmax(1), b.argmax(1), groups, n=60)
    assert r["diff"] > 0 and r["ci95"][0] <= r["diff"] <= r["ci95"][1] + 1e-9 and 0 <= r["p_value"] <= 1


def test_uniform_f1():
    y = np.array([0] * 90 + [1] * 10 + [2] * 5 + [3] * 5); p = y.copy(); p[:9] = 1
    assert metrics.macro_f1_uniform(y, y) == 1.0 and metrics.macro_f1_uniform(y, p) < 1.0


def test_retrieval_precision():
    rng = np.random.default_rng(0)
    cent = rng.normal(0, 3, (4, 16)); yg = rng.integers(0, 4, 800); yq = rng.integers(0, 4, 100)
    Xg, Xq = cent[yg] + rng.normal(0, 1, (800, 16)), cent[yq] + rng.normal(0, 1, (100, 16))
    out, idx = retrieval.precision_at_k(Xq, yq, Xg, yg)
    assert idx.shape == (100, 10) and out["global"][5] > 0.8 > out["hasard"] and set(out["par_classe"]) == {0, 1, 2, 3}


def test_experiment_log():
    import pandas as pd
    meta = pd.DataFrame({"part": ["a", "a", "b"], "pair_id": ["1", "2", "3"], "fi": [0, 1, 2], "split": ["train", "val", "test"]})
    assert experiment.split_fingerprint(meta) == experiment.split_fingerprint(meta.iloc[::-1])     # indépendant de l'ordre
    L = experiment.ExperimentLog(os.path.join(tempfile.mkdtemp(), "x", "exp.jsonl"))
    L.log("vitS_s42", {"lr": 3e-5, "seed": 42}, {"val_f1": 0.72}, 12.5); rec = L.read()
    assert len(rec) == 1 and rec[0]["config"]["seed"] == 42 and "python" in rec[0]["env"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("OK", n)


# ---- v2.1 : raccourcis et échantillonnage apparié aux catastrophes ----
def _fake_buildings(seed=0):
    import pandas as pd
    r = np.random.default_rng(seed); rows = []
    # A : ouragan (beaucoup de dégâts, peu d'intacts) ; B : séisme (presque que des intacts) ; C : incendie (intact ou détruit)
    for dis, probs, n in (("A", [.2, .35, .3, .15], 4000), ("B", [.99, .005, .004, .001], 8000), ("C", [.7, .01, .01, .28], 3000)):
        cls = r.choice(4, n, p=probs); rows.append(pd.DataFrame({"disaster": dis, "cls": cls, "area": r.gamma(4, 150, n) * (1 + .5 * (cls == 2)),
                                                               "w": r.gamma(4, 8, n), "h": r.gamma(4, 8, n), "border": (r.random(n) < .06).astype(int),
                                                               "part": dis, "pair_id": r.integers(0, 40, n).astype(str), "split": "train"}))
    return pd.concat(rows, ignore_index=True)


def test_matched_sampling_reduces_disaster_signal():
    from xbdp import sampling, shortcuts
    b = _fake_buildings(); caps = {"train_per_class": 1500}
    v0 = shortcuts.cramers_v(*(lambda s: (s.disaster, (s.cls > 0)))(sampling.select_buildings(b, caps, 0, 1, match_alpha=0.0)))
    s1 = sampling.select_buildings(b, caps, 0, 1, match_alpha=1.0)
    v1 = shortcuts.cramers_v(s1.disaster, s1.cls > 0)
    assert v1 < v0                                                     # « intact vs endommagé » dépend moins de la catastrophe
    assert s1[s1.cls == 0].groupby("disaster").size().min() >= 300     # chaque catastrophe garde un minimum d'intacts
    s0 = sampling.select_buildings(b.assign(split=np.where(np.arange(len(b)) % 3 == 0, "val", "train")), {**caps, "val": 800}, 0, 1, match_alpha=0.0)
    sA = sampling.select_buildings(b.assign(split=np.where(np.arange(len(b)) % 3 == 0, "val", "train")), {**caps, "val": 800}, 0, 1, match_alpha=1.0)
    key = lambda d: sorted(zip(d[d.split == "val"].part, d[d.split == "val"].pair_id, d[d.split == "val"].cls, d[d.split == "val"].area.round(3)))
    assert key(s0) == key(sA)                                         # le split d'évaluation est strictement identique avec ou sans appariement
    assert (s1.cls == 0).sum() <= 1500 and len(sampling._quotas({"a": 10, "b": 1000}, {"a": .9, "b": .1}, 500)) == 2
    q = sampling._quotas({"a": 10, "b": 1000}, {"a": .9, "b": .1}, 500); assert q["a"] == 10 and abs(sum(q.values()) - 500) <= 2


def test_shortcut_references_and_concentration():
    from xbdp import shortcuts
    b = _fake_buildings(1); tr, te = b.iloc[::2], b.iloc[1::2]
    rep = shortcuts.shortcut_report(tr, te); assert set(rep.index) == {"ref_catastrophe_seule", "ref_geometrie_seule", "ref_catastrophe+geometrie"}
    assert (rep["macro-F1"] > 0.15).all() and rep.loc["ref_catastrophe+geometrie", "macro-F1"] >= rep.loc["ref_catastrophe_seule", "macro-F1"] - 0.05
    conc = shortcuts.class_concentration(b); assert conc.loc["minor-damage", "top-1"] > 0.5            # les « minor » viennent surtout de A
    assert 0.2 < shortcuts.cramers_v(b.disaster, b.cls) < 1.0


if __name__ == "__main__":
    test_matched_sampling_reduces_disaster_signal(); print("OK matched"); test_shortcut_references_and_concentration(); print("OK shortcuts")
