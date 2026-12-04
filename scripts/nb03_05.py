from nbbuild import md, code, save, SETUP, LOAD


# ============================================================== 03 : BASELINE CLASSIQUE
c = []
c.append(md("""
# 03 — Baseline classique : descripteurs + classifieurs
Premier point de comparaison, **avant** toute représentation apprise. Descripteurs calculés dans le masque du bâtiment :
différences de **couleur**, de **texture** (Laplacien, contours, LBP) et de **HOG** entre l'avant et l'après (702 valeurs, déjà calculées en 02 : `desc.npy`).
Classifieurs : régression logistique, SVM à noyau RBF, forêt aléatoire.
"""))
c.append(code(SETUP)); c.append(code(LOAD))
c.append(code('''
D = np.load(f"{P.path}/desc.npy").astype(np.float32)
sc = StandardScaler().fit(D[tr]); Z = np.nan_to_num(sc.transform(D)).astype(np.float32)
Ytr = y_all[tr]; print("train", Z[tr].shape, "| val", len(va), "| test", len(te))
'''))
c.append(md("## 1. Trois classifieurs classiques\nLe test garde sa distribution naturelle (≈ 80 % no-damage) : on rapporte aussi la version **à priors corrigés** (EM) qui compense l'entraînement équilibré."))
c.append(code('''
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
def with_prior(name, pro_v, pro_t):
    _, av = prior.em_prior(pro_v, train_prior); _, at = prior.em_prior(pro_t, train_prior)
    evaluate(name + " + priors", av.argmax(1), at.argmax(1), note="priors corrigés par EM")
t0 = time.time()
lr = LogisticRegression(C=0.3, max_iter=400, class_weight="balanced").fit(Z[tr], Ytr)
pv, pt = lr.predict_proba(Z[va]), lr.predict_proba(Z[te]); evaluate("baseline_logreg", pv.argmax(1), pt.argmax(1), pv, pt); with_prior("baseline_logreg", pv, pt)
rng = np.random.default_rng(0); sub = rng.choice(tr, min(len(tr), 3000 if QUICK else 12000), replace=False)
svm = SVC(kernel="rbf", C=3, gamma="scale", class_weight="balanced").fit(Z[sub], y_all[sub])
evaluate("baseline_svm_rbf", svm.predict(Z[va]), svm.predict(Z[te]), note=f"entraîné sur {len(sub):,} exemples")
rf = RandomForestClassifier(n_estimators=60 if QUICK else 300, min_samples_leaf=2, n_jobs=-1, class_weight="balanced_subsample", random_state=0).fit(Z[tr], Ytr)
pv, pt = rf.predict_proba(Z[va]), rf.predict_proba(Z[te]); evaluate("baseline_random_forest", pv.argmax(1), pt.argmax(1), pv, pt); with_prior("baseline_random_forest", pv, pt)
print(f"[{time.time()-t0:.0f}s]"); display(pd.DataFrame(RESULTS).round(4))
'''))
c.append(md("## 2. Analyse : quelles familles de descripteurs comptent ? quelles classes se confondent ?"))
c.append(code('''
imp = pd.DataFrame(descriptors.group_importance(rf.feature_importances_), columns=["famille", "importance"]).sort_values("importance")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2)); ax[0].barh(imp.famille, imp.importance); ax[0].set_title("Importance par famille de descripteurs (RF)")
cm = metrics.conf(y_all[te], rf.predict(Z[te])); im = ax[1].imshow(cm, cmap="Blues", vmin=0, vmax=1); ax[1].set_xticks(range(4)); ax[1].set_yticks(range(4))
ax[1].set_xticklabels(CLASSES, rotation=30); ax[1].set_yticklabels(CLASSES); ax[1].set_title("Matrice de confusion (test, RF, normalisée par ligne)"); ax[1].grid(False)
for i in range(4):
    for j in range(4): ax[1].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black")
plt.tight_layout(); plt.savefig(f"{OUT}/fig/03_baseline.png"); plt.show()
print("Résultats par classe (test, RF) :"); display(metrics.per_class(y_all[te], rf.predict(Z[te])).round(3))
'''))
c.append(md("""
## 3. L'audit d'étiquettes aide-t-il ? (entraîner sur `train` propre vs complet)
Même modèle, mêmes hyperparamètres ; seule change la liste des exemples d'entraînement. La validation et le test ne sont **jamais** nettoyés.
"""))
c.append(code('''
rows = []
for nm, ix in (("train complet", tr), ("train propre (sans suspects)", tr_clean)):
    m = LogisticRegression(C=0.3, max_iter=400, class_weight="balanced").fit(Z[ix], y_all[ix])
    rows.append({"entraînement": nm, "n": len(ix), "val macro-F1": metrics.scores(y_all[va], m.predict(Z[va]))["macro_f1"],
                 "test macro-F1": metrics.scores(y_all[te], m.predict(Z[te]))["macro_f1"]})
display(pd.DataFrame(rows).round(4))
pd.DataFrame(RESULTS).to_csv(f"{OUT}/results_03_baseline.csv", index=False)
'''))
save("notebooks/03_baseline_classique.ipynb", c)

# ============================================================== 04 : DINO + linear probe
c = []
c.append(md("""
# 04 — Représentations apprises : embeddings DINO + *linear probing*
Un ViT-S/16 pré-entraîné **sans étiquettes** (DINO, auto-supervisé) encode la vignette *avant* et la vignette *après* (poids partagés).
Pour chacune : `[CLS, moyenne des patchs à l'intérieur du masque du bâtiment]` (768 valeurs). L'encodeur reste **gelé** : seul un classifieur linéaire apprend.

Ablations (utiles pour le rapport) : après seul, différence seule, avant+après+diff.
Évaluation de la généralisation : **leave-one-disaster-out** (catastrophe jamais vue).
Nécessite un GPU (Kaggle T4 suffisant) et Internet (téléchargement des poids DINO).
"""))
c.append(code(SETUP)); c.append(code(LOAD))
c.append(code('''
import torch
from xbdp import nets, embed
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARCH, IMG = ("tiny", 64) if QUICK else ("vits16", 224)
net = nets.SiameseViT(arch=ARCH, img_size=IMG, unfreeze_last=0).to(device).eval()
os.makedirs(f"{OUT}/emb", exist_ok=True)
def get_emb(split):
    f = f"{OUT}/emb/dino_{ARCH}_{split}.npy"                    # dossier emb/ : aucun conflit avec les fichiers de vignettes
    if os.path.exists(f): return np.load(f)
    e = embed.extract_embeddings(net, P, P.index(split), device=device); np.save(f, e); return e
t0 = time.time(); E = {s: get_emb(s) for s in ("train", "val", "test")}
print({k: v.shape for k, v in E.items()}, f"[{time.time()-t0:.0f}s]")
assert all(v.ndim == 3 and v.shape[1] == 2 for v in E.values())
'''))
c.append(md("""
## 0. Diagnostic de fuite : la validation et le test sont-ils trop proches du train ?
Pour des requêtes de validation et de test, similarité cosinus maximale (embedding DINO de l'image *après*) avec le train. Si la validation avait nettement plus de quasi-doublons que le test,
son score serait optimiste (c'est le cas d'une validation découpée par vignette, pas par image). Avec le split **par image** de ce dépôt, les deux parts doivent être proches.
"""))
c.append(code('''
from xbdp import retrieval
rng = np.random.default_rng(0); gal = rng.choice(len(tr), min(len(tr), 30000), replace=False); Xg = E["train"][:, 1][gal].astype(np.float32); LEAK = {}
for sp in ("val", "test"):
    q = rng.choice(len(E[sp]), min(len(E[sp]), 3000), replace=False); _, sim = retrieval.knn_cosine(E[sp][:, 1][q].astype(np.float32), Xg, k=1); LEAK[sp] = sim[:, 0]
for thr in (0.90, 0.95, 0.98): print(f"part avec un voisin du train de similarité > {thr} : validation {np.mean(LEAK['val'] > thr):.3f} | test {np.mean(LEAK['test'] > thr):.3f}")
print("-> validation nettement plus proche du train que le test : fuite possible (score de validation optimiste)." if np.mean(LEAK["val"] > 0.95) > 2 * max(np.mean(LEAK["test"] > 0.95), 0.01) else "-> pas de sur-proximité nette de la validation (n'exclut pas toute fuite).")
'''))
c.append(md("## 1. Linear probing et ablations"))
c.append(code('''
def feats(e, kind):
    a, b = e[:, 0].astype(np.float32), e[:, 1].astype(np.float32)
    return {"après seul": b, "différence |après-avant|": np.abs(b - a), "avant+après+diff+produit": embed.pair_features(e)}[kind]
ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
rows = []
for kind in ("après seul", "différence |après-avant|", "avant+après+diff+produit"):
    Xtr, Xva, Xte = (feats(E[s], kind) for s in ("train", "val", "test"))
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=0.05, max_iter=200, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    pv, pt = clf.predict_proba(sc.transform(Xva)), clf.predict_proba(sc.transform(Xte))
    rows.append({"features": kind, "dim": Xtr.shape[1], "val macro-F1": metrics.scores(yva, pv.argmax(1))["macro_f1"], "test macro-F1": metrics.scores(yte, pt.argmax(1))["macro_f1"]})
    if kind.startswith("avant"): PV, PT = pv, pt; best_clf, best_sc = clf, sc
display(pd.DataFrame(rows).round(4))
evaluate("dino_probe", PV.argmax(1), PT.argmax(1), PV, PT)
_, av = prior.em_prior(PV, train_prior); _, at = prior.em_prior(PT, train_prior); evaluate("dino_probe + priors", av.argmax(1), at.argmax(1), note="priors corrigés par EM")
display(metrics.per_class(yte, PT.argmax(1)).round(3)); pd.DataFrame(RESULTS).to_csv(f"{OUT}/results_04_probe.csv", index=False)
'''))
c.append(md("## 2. Visualiser l'espace latent (PCA de la différence d'embeddings)"))
c.append(code('''
from sklearn.decomposition import PCA
rng = np.random.default_rng(0); ix = rng.choice(len(va), min(len(va), 4000), replace=False)
Zd = feats(E["val"], "différence |après-avant|")[ix]; pca = PCA(2, random_state=0).fit(Zd); pc = pca.transform(Zd)
plt.figure(figsize=(6.5, 5.5))
for k in range(4): m = y_all[va][ix] == k; plt.scatter(pc[m, 0], pc[m, 1], s=6, alpha=.45, color=np.array(COLORS_RGB[k])/255, label=CLASSES[k])
plt.legend(markerscale=3); plt.title(f"PCA de |après - avant| (val) — variance expliquée {pca.explained_variance_ratio_.sum():.0%}"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/04_pca.png"); plt.show()
'''))
c.append(md("""
## 3. Leave-one-disaster-out (catastrophe jamais vue)
On entraîne sur toutes les catastrophes **sauf une** et on teste sur celle-ci (lignes `train` + `val`, qui sont équilibrées ou naturelles selon le split : on rapporte la *balanced accuracy*).
Écart attendu avec la validation « catastrophes connues » : c'est la limite de généralisation à documenter.
"""))
c.append(code('''
pool = np.concatenate([tr, va]); Epool = np.concatenate([E["train"], E["val"]]); X = embed.pair_features(Epool); yy = y_all[pool]; dd = disaster[pool]
pca = PCA(128 if not QUICK else 32, random_state=0).fit(X[:: max(1, len(X)//20000)]); Xp = pca.transform(X)
res = []
for d in sorted(set(dd)):
    te_m = dd == d
    if te_m.sum() < 100: continue
    trm = np.where(~te_m)[0]; trm = np.random.default_rng(0).choice(trm, min(len(trm), 20000), replace=False)
    s = StandardScaler().fit(Xp[trm]); m = LogisticRegression(C=0.1, max_iter=200, class_weight="balanced").fit(s.transform(Xp[trm]), yy[trm])
    p = m.predict(s.transform(Xp[te_m])); res.append({"catastrophe": d, "n": int(te_m.sum()), "bal-acc": metrics.scores(yy[te_m], p)["bal_acc"], "macro-F1": metrics.scores(yy[te_m], p)["macro_f1"]})
lodo = pd.DataFrame(res).sort_values("bal-acc"); display(lodo.round(3)); lodo.to_csv(f"{OUT}/results_04_lodo.csv", index=False)
print(f"LODO moyenne : bal-acc {lodo['bal-acc'].mean():.3f} | min {lodo['bal-acc'].min():.3f} | max {lodo['bal-acc'].max():.3f}")
plt.figure(figsize=(7, 4)); plt.barh(lodo.catastrophe, lodo["bal-acc"]); plt.axvline(.25, ls="--", c="gray"); plt.title("Leave-one-disaster-out (balanced accuracy)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/04_lodo.png"); plt.show()
'''))
c.append(md("""
## 4. Recherche d'images par le contenu (CBIR) — module spécialisé du cours
Pour une vignette requête (validation), on retrouve ses `k` plus proches voisins **dans le train** (cosinus sur `|après - avant|` DINO) : un bon descripteur ramène des bâtiments ayant subi *le même niveau de dégât*.
Aucune image n'est commune entre requêtes et galerie (split par image). On mesure la **précision@k** (part de voisins de même classe) contre un tirage au hasard.
"""))
c.append(code('''
from xbdp import retrieval
rng = np.random.default_rng(0); gal = rng.choice(len(tr), min(len(tr), 30000), replace=False); qry = rng.choice(len(va), min(len(va), 2000), replace=False)
Xg, Xq = feats(E["train"], "différence |après-avant|")[gal], feats(E["val"], "différence |après-avant|")[qry]
out, nn_idx = retrieval.precision_at_k(Xq, y_all[va][qry], Xg, y_all[tr][gal], ks=(1, 5, 10))
tab = pd.DataFrame({"global": out["global"], **{CLASSES[c]: v for c, v in out["par_classe"].items()}}).T; tab.columns = [f"P@{k}" for k in tab.columns]
display(tab.round(3)); print(f"Référence tirage au hasard (priors du train) : P@k ≈ {out['hasard']:.3f}")
fig, ax = plt.subplots(4, 6, figsize=(13, 9))
for r, c_ in enumerate(range(4)):
    qs = np.where(y_all[va][qry] == c_)[0]
    if not len(qs): continue
    q = qs[0]; ax[r, 0].imshow(np.array(P.post[int(va[qry[q]])])); ax[r, 0].set_title(f"requête : {CLASSES[c_]}", fontsize=8)
    for j in range(5):
        g = int(tr[gal[nn_idx[q, j]]]); ax[r, j + 1].imshow(np.array(P.post[g])); ax[r, j + 1].set_title(CLASSES[int(y_all[g])], fontsize=8)
for a_ in ax.ravel(): a_.axis("off")
plt.suptitle("CBIR : une requête (gauche) et ses 5 plus proches voisins du train (vignettes « après »)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/04_cbir.png"); plt.show()
tab.to_csv(f"{OUT}/results_04_cbir.csv")
'''))
save("notebooks/04_embeddings_dino_probe.ipynb", c)

# ============================================================== 05 : ENSEMBLES
c = []
c.append(md("""
# 05 — Méthodes d'ensemble : bagging (OOB), boosting, stacking avec prédictions hors-échantillon
* **Bagging** : forêt aléatoire, erreur *out-of-bag* en fonction du nombre d'arbres.
* **Boosting** : AdaBoost (souches) et gradient boosting (HistGradientBoosting ; XGBoost si installé).
* **Stacking** : plusieurs apprenants de base (sur les descripteurs classiques et sur les embeddings DINO) produisent des probabilités
  **hors-échantillon** (validation croisée groupée par image, pour éviter toute fuite) ; un méta-classifieur les combine.
Entrées : `desc.npy` (notebook 02) et `emb/dino_*.npy` (notebook 04).
"""))
c.append(code(SETUP)); c.append(code(LOAD))
c.append(code('''
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupKFold
from xbdp import features
ARCH = "tiny" if QUICK else "vits16"
D = np.load(f"{P.path}/desc.npy").astype(np.float32); D = np.nan_to_num(StandardScaler().fit(D[tr]).transform(D)).astype(np.float32)
E = {s: np.load(f"{OUT}/emb/dino_{ARCH}_{s}.npy") for s in ("train", "val", "test")}
Fd = {s: features.pair_features(E[s]) for s in E}; sc = StandardScaler().fit(Fd["train"])
pca = PCA(64 if QUICK else 192, random_state=0).fit(sc.transform(Fd["train"])[:: max(1, len(tr)//20000)])
G = {s: pca.transform(sc.transform(Fd[s])).astype(np.float32) for s in Fd}                       # embeddings DINO réduits par PCA
sets = {"desc": {"train": D[tr], "val": D[va], "test": D[te]}, "dino": G}
sub = np.random.default_rng(0).choice(len(tr), min(len(tr), 3000 if QUICK else 40000), replace=False)    # sous-échantillon pour les ensembles
ytr = y_all[tr][sub]; gtr = group[tr][sub]; Xs = {k: {s: v[s] for s in v} for k, v in sets.items()}
print("train utilisé :", len(sub), "| desc", D.shape[1], "| dino (PCA)", G["train"].shape[1])
'''))
c.append(md("## 1. Bagging : forêt aléatoire et erreur OOB"))
c.append(code('''
oob = []
for n in ([20, 50] if QUICK else [25, 50, 100, 200, 400]):
    rf = RandomForestClassifier(n_estimators=n, oob_score=True, min_samples_leaf=2, n_jobs=-1, class_weight="balanced_subsample", random_state=0).fit(Xs["desc"]["train"][sub], ytr)
    oob.append((n, 1 - rf.oob_score_))
plt.figure(figsize=(5.5, 3.6)); plt.plot(*zip(*oob), "o-"); plt.xlabel("nombre d'arbres"); plt.ylabel("erreur OOB"); plt.title("Bagging : erreur out-of-bag"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/05_oob.png"); plt.show()
pv, pt = rf.predict_proba(Xs["desc"]["val"]), rf.predict_proba(Xs["desc"]["test"]); evaluate("bagging_rf_desc", pv.argmax(1), pt.argmax(1), pv, pt, note=f"OOB={1-rf.oob_score_:.3f}")
'''))
c.append(md("## 2. Boosting"))
c.append(code('''
ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, class_weight="balanced"), n_estimators=60 if QUICK else 200, learning_rate=0.5, random_state=0).fit(Xs["desc"]["train"][sub], ytr)
pv, pt = ada.predict_proba(Xs["desc"]["val"]), ada.predict_proba(Xs["desc"]["test"]); evaluate("adaboost_desc", pv.argmax(1), pt.argmax(1), pv, pt)
hgb = HistGradientBoostingClassifier(max_iter=80 if QUICK else 250, learning_rate=0.08, class_weight="balanced", random_state=0).fit(Xs["desc"]["train"][sub], ytr)
pv, pt = hgb.predict_proba(Xs["desc"]["val"]), hgb.predict_proba(Xs["desc"]["test"]); evaluate("gradient_boosting_desc", pv.argmax(1), pt.argmax(1), pv, pt)
Xcat = {s: np.concatenate([Xs["desc"][s], Xs["dino"][s]], 1) for s in ("train", "val", "test")}
hgb2 = HistGradientBoostingClassifier(max_iter=80 if QUICK else 250, learning_rate=0.08, class_weight="balanced", random_state=0).fit(Xcat["train"][sub], ytr)
pv, pt = hgb2.predict_proba(Xcat["val"]), hgb2.predict_proba(Xcat["test"]); evaluate("gradient_boosting_desc+dino", pv.argmax(1), pt.argmax(1), pv, pt)
try:
    import xgboost as xgb
    xg = xgb.XGBClassifier(n_estimators=100 if QUICK else 400, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.6, tree_method="hist", n_jobs=-1).fit(Xcat["train"][sub], ytr)
    pv, pt = xg.predict_proba(Xcat["val"]), xg.predict_proba(Xcat["test"]); evaluate("xgboost_desc+dino", pv.argmax(1), pt.argmax(1), pv, pt)
except ImportError:
    print("xgboost non installé : `pip install xgboost` pour activer cette ligne")
'''))
c.append(md("""
## 3. Stacking avec prédictions hors-échantillon (OOF)
Chaque apprenant de base est entraîné en validation croisée groupée par image ; ses probabilités sur les exemples *non vus* forment les entrées du méta-classifieur.
Les apprenants finaux (réentraînés sur tout `train`) servent ensuite pour `val` et `test`.
"""))
c.append(code('''
bases = {"logreg_desc": ("desc", lambda: LogisticRegression(C=0.3, max_iter=300, class_weight="balanced")),
         "hgb_desc": ("desc", lambda: HistGradientBoostingClassifier(max_iter=60 if QUICK else 150, learning_rate=0.1, class_weight="balanced", random_state=0)),
         "logreg_dino": ("dino", lambda: LogisticRegression(C=0.1, max_iter=300, class_weight="balanced")),
         "hgb_dino": ("dino", lambda: HistGradientBoostingClassifier(max_iter=60 if QUICK else 150, learning_rate=0.1, class_weight="balanced", random_state=0))}
gkf = GroupKFold(n_splits=3 if QUICK else 5)
OOF = {k: np.zeros((len(sub), 4)) for k in bases}; FIN = {k: {} for k in bases}
for k, (fs, mk) in bases.items():
    X = Xs[fs]["train"][sub]
    for a, v in gkf.split(X, ytr, groups=gtr):
        m = mk().fit(X[a], ytr[a]); tmp = np.zeros((len(v), 4)); tmp[:, m.classes_] = m.predict_proba(X[v]); OOF[k][v] = tmp
    m = mk().fit(X, ytr); FIN[k] = {s: m.predict_proba(Xs[fs][s]) for s in ("val", "test")}
    print(f"{k:14s} macro-F1 hors-échantillon (train) : {metrics.scores(ytr, OOF[k].argmax(1))['macro_f1']:.4f}")
Ztr = np.concatenate([OOF[k] for k in bases], 1); meta = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced").fit(Ztr, ytr)
Zv, Zt = (np.concatenate([FIN[k][s] for k in bases], 1) for s in ("val", "test"))
pv, pt = meta.predict_proba(Zv), meta.predict_proba(Zt); evaluate("stacking", pv.argmax(1), pt.argmax(1), pv, pt)
avg_v, avg_t = (np.mean([FIN[k][s] for k in bases], 0) for s in ("val", "test")); evaluate("moyenne_des_bases", avg_v.argmax(1), avg_t.argmax(1), avg_v, avg_t)
tp = np.bincount(ytr, minlength=4) / len(ytr); _, av = prior.em_prior(pv, tp); _, at = prior.em_prior(pt, tp); evaluate("stacking + priors", av.argmax(1), at.argmax(1), note="priors corrigés par EM")
'''))
c.append(md("## 4. Comparaison"))
c.append(code('''
R = pd.DataFrame(RESULTS).sort_values("test macro-F1"); display(R.round(4)); R.to_csv(f"{OUT}/results_05_ensembles.csv", index=False)
plt.figure(figsize=(8, 4.5)); plt.barh(R["modèle"], R["test macro-F1"]); plt.xlabel("macro-F1 (test)"); plt.title("Méthodes d'ensemble"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/05_comparaison.png"); plt.show()
'''))
save("notebooks/05_ensembles_stacking.ipynb", c)
