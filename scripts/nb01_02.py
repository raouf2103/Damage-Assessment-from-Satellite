from nbbuild import md, code, save, SETUP

# ============================================================== 01 : ANALYSE DU DATASET
c = []
c.append(md("""
# 01 — Analyse complète du dataset xBD
**But :** comprendre le jeu *avant* de modéliser : effectifs par catastrophe et par classe, déséquilibre, taille des bâtiments,
conditions de prise de vue (angle, soleil, nuages, décalage avant/après) et ce qui rend certaines classes difficiles.
Les décisions de nettoyage du notebook 02 s'appuient sur ces chiffres.

Entrées : images + JSON xBD bruts. Sorties (dans `OUT`) : catalogues CSV, figures `fig/*.png`, `analysis_summary.json`.
"""))
c.append(code(SETUP))
c.append(md("## 1. Inventaire : paires, bâtiments, étiquettes"))
c.append(code('''
root = config.xbd_root()
pairs = io.list_pairs(root, max_pairs=60 if QUICK else None)
print(f"{len(pairs):,} paires d'images dans {root}")
t0 = time.time()
pdf, bdf = catalog.build_catalogs(pairs)
print(f"{len(bdf):,} bâtiments, {int((bdf.cls < 0).sum()):,} non étiquetés (un-classified)  [{time.time()-t0:.0f}s]")
pdf.to_csv(f"{OUT}/catalog_pairs.csv", index=False); bdf.to_csv(f"{OUT}/catalog_buildings.csv.gz", index=False)
b = bdf.merge(pdf[["part", "pair_id", "split_official"]], on=["part", "pair_id"])
tab = b[b.cls >= 0].pivot_table(index="split_official", columns="cls", values="area", aggfunc="size", fill_value=0)
tab.columns = CLASSES; tab["total"] = tab.sum(1); tab["paires"] = pdf.groupby("split_official").size()
display(tab)
'''))
c.append(md("""
## 2. Déséquilibre des classes
Les bâtiments intacts dominent largement. Un modèle qui prédit toujours « no-damage » a donc une bonne exactitude mais un macro-F1 médiocre :
on utilisera **macro-F1** et **balanced accuracy** comme métriques principales.
"""))
c.append(code('''
cnt = b[b.cls >= 0].cls.value_counts().sort_index()
frac = cnt / cnt.sum()
print(pd.DataFrame({"effectif": cnt.values, "part": (100*frac.values).round(2).astype(str) + " %"}, index=CLASSES))
print(f"rapport classe majoritaire / minoritaire : {cnt.max()/cnt.min():.1f}")
bd = b[b.cls >= 0].groupby(["disaster", "cls"]).size().unstack(fill_value=0); bd.columns = CLASSES
share = bd.div(bd.sum(1), axis=0)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].bar(CLASSES, cnt.values, color=[np.array(x)/255 for x in COLORS_RGB]); ax[0].set_yscale("log"); ax[0].set_title("Bâtiments par classe (échelle log)")
share.plot.barh(stacked=True, ax=ax[1], color=[np.array(x)/255 for x in COLORS_RGB], legend=False); ax[1].set_title("Répartition des classes par catastrophe"); ax[1].set_xlabel("part")
plt.tight_layout(); plt.savefig(f"{OUT}/fig/01_classes.png"); plt.show()
bd["total"] = bd.sum(1); display(bd.sort_values("total", ascending=False))
'''))
c.append(md("""
## 3. Géométrie des bâtiments
Les petits bâtiments (toits de quelques pixels) ont peu d'information visuelle : leur étiquette est plus incertaine.
On regarde la distribution des aires par classe, la part de bâtiments très petits et ceux touchant le bord de l'image (vue tronquée).
"""))
c.append(code('''
bb = b[b.cls >= 0].copy(); bb["classe"] = bb.cls.map(dict(enumerate(CLASSES)))
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].boxplot([np.log10(bb[bb.cls == k].area.clip(lower=1)) for k in range(4)], showfliers=False); ax[0].set_xticklabels(CLASSES)
ax[0].set_ylabel("log10(aire en pixels²)"); ax[0].set_title("Aire des bâtiments par classe")
for k in range(4): ax[1].hist(np.log10(bb[bb.cls == k].area.clip(lower=1)), bins=60, alpha=.5, density=True, label=CLASSES[k], color=np.array(COLORS_RGB[k])/255)
ax[1].legend(); ax[1].set_title("Distribution des aires"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/01_aires.png"); plt.show()
geo = bb.groupby("classe").agg(aire_med=("area", "median"), part_lt25=("area", lambda a: (a < 25).mean()), part_lt100=("area", lambda a: (a < 100).mean()), bord=("border", "mean")).loc[CLASSES]
display(geo.round(3))
'''))
c.append(md("## 4. Contenu des images et conditions de prise de vue"))
c.append(code('''
pdf["part_endommagee"] = (pdf.n_c1 + pdf.n_c2 + pdf.n_c3) / pdf.n_buildings.clip(lower=1)
print(f"images sans bâtiment : {(pdf.n_buildings == 0).mean():.1%} | images avec au moins un bâtiment endommagé : {((pdf.n_c1+pdf.n_c2+pdf.n_c3) > 0).mean():.1%}")
cols = ["off_nadir_angle_post", "sun_elevation_post", "gap_days", "gsd_post"]
meta = pdf.groupby("disaster")[cols + ["part_endommagee"]].agg(["mean"]).round(2); meta.columns = [c[0] for c in meta.columns]
meta["images"] = pdf.groupby("disaster").size(); display(meta.sort_values("part_endommagee"))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a, col, ttl in zip(ax, ["off_nadir_angle_post", "sun_elevation_post", "gap_days"], ["angle hors-nadir (°)", "élévation du soleil (°)", "écart avant/après (jours)"]):
    a.scatter(pdf[col], pdf.part_endommagee, s=6, alpha=.35); a.set_xlabel(ttl); a.set_ylabel("part de bâtiments endommagés")
plt.tight_layout(); plt.savefig(f"{OUT}/fig/01_metadata.png"); plt.show()
'''))
c.append(md("""
## 5. Qualité des images (nuages, zones noires, flou, décalage avant/après)
Un **décalage** entre l'avant et l'après (mauvais recalage) ou un **nuage** fabrique de faux « changements » qui ressemblent à des dégâts.
On estime ces indicateurs sur toutes les paires puis on marque les paires douteuses (`bad_pair`). Règle utilisée en 02 : elles sont
**retirées de l'entraînement uniquement** (jamais du test, pour garder une évaluation honnête).
"""))
c.append(code('''
t0 = time.time(); q = quality.quality_table(pairs); q.to_csv(f"{OUT}/quality.csv", index=False)
print(f"qualité calculée sur {len(q):,} paires [{time.time()-t0:.0f}s]")
SHIFT, CLOUD, DARK = 12.0, 0.35, 0.40
q["bad_pair"] = ((q.shift_px > SHIFT) | (q.cloud_pre > CLOUD) | (q.cloud_post > CLOUD) | (q.dark_pre > DARK) | (q.dark_post > DARK)).astype(int)
q = q.merge(pdf[["part", "pair_id", "disaster", "part_endommagee"]], on=["part", "pair_id"])
print(f"paires douteuses : {q.bad_pair.mean():.1%}  (décalage > {SHIFT}px, nuage > {CLOUD:.0%}, zone noire > {DARK:.0%})")
fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
for a, col, ttl in zip(ax, ["shift_px", "cloud_post", "illum_diff", "blur_post"], ["décalage estimé (px)", "fraction nuageuse (après)", "écart de luminosité", "netteté (var. Laplacien)"]):
    a.hist(q[col].clip(upper=q[col].quantile(.99)), bins=50); a.set_title(ttl)
plt.tight_layout(); plt.savefig(f"{OUT}/fig/01_qualite.png"); plt.show()
display(q.groupby("disaster")[["shift_px", "cloud_post", "illum_diff", "bad_pair"]].mean().round(3))
print("corrélation décalage <-> part endommagée :", round(q[["shift_px", "part_endommagee"]].corr().iloc[0, 1], 3))
'''))
c.append(md("## 6. À quoi ressemblent les classes ? (avant / après, contour du bâtiment)"))
c.append(code('''
rng = np.random.default_rng(0)
info = {(p["part"], p["id"]): p for p in pairs}
tr = b[(b.split_official == "train") & (b.cls >= 0) & (b.area >= 100)]
fig, ax = plt.subplots(4, 6, figsize=(15, 10.5))
for k in range(4):
    rows = tr[tr.cls == k]
    for j in range(3):
        r = rows.iloc[int(rng.integers(len(rows)))]; p = info[(r.part, r.pair_id)]
        pre, post = io.read_rgb(p["pre"]), io.read_rgb(p["post"])
        rings = io.parse_wkt(io.read_json(p["label_post"])["features"]["xy"][int(r.fi)]["wkt"])
        a, bb_, m, chg, _ = crops._crop_one(pre, post, rings, (r.x0, r.y0, r.x1, r.y1), 128, 0.8, 24)
        import cv2
        cnt_, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for t, img in ((0, a), (1, bb_)):
            im = img.copy(); cv2.drawContours(im, cnt_, -1, (255, 255, 0), 1)
            ax[k, 2*j+t].imshow(im); ax[k, 2*j+t].axis("off"); ax[k, 2*j+t].set_title(f"{CLASSES[k]} - {'avant' if t == 0 else 'après'}", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig/01_exemples.png"); plt.show()
'''))
c.append(md("""
## 7. Contrôles anti-raccourcis et problèmes du dataset
Avant de modéliser : *que peut-on prédire sans regarder le dégât ?* Si la catastrophe seule, ou la taille du bâtiment seule, donne déjà un macro-F1 élevé,
un modèle peut réussir en reconnaissant le **contexte** (ouragan, incendie, tsunami…). On vérifie aussi : complétude de la copie Kaggle, split par catastrophe,
effet du filtre « paires douteuses » par classe, et écart de dates avant/après (changements sans rapport avec la catastrophe).
"""))
c.append(code('''
from xbdp import shortcuts
PROBLEMS = []
# (a) complétude de la copie par rapport au xBD complet (Gupta et al. 2019) -------------------------------------------------------------
OFF = {"images": 22068, "polygones": 850736, "split_images": {"train": 18336, "test": 1866, "hold": 1866}}
n_img = 2 * len(pdf); by_split = (2 * pdf.groupby("split_official").size()).to_dict()
print(f"Copie utilisée : {n_img:,} images ({n_img/OFF['images']:.0%} du xBD complet) et {len(bdf):,} polygones ({len(bdf)/OFF['polygones']:.0%}).")
for sp in ("train", "test", "hold"): print(f"  {sp:5s}: {by_split.get(sp, 0):>6,} images = {by_split.get(sp, 0)/OFF['split_images'][sp]:.0%} du split officiel")
if n_img / OFF["images"] < 0.6: PROBLEMS.append(("copie incomplète", f"{n_img/OFF['images']:.0%} des images du xBD (train officiel à {by_split.get('train',0)/OFF['split_images']['train']:.0%}, test/hold complets) : {pdf.disaster.nunique()} catastrophes seulement",
                                                 "à écrire dans le rapport (généralisation limitée à ces catastrophes) ; ne pas comparer aux scores publiés sur le xBD complet"))
# (b) catastrophes x split, priors par split ---------------------------------------------------------------------------------------------
display(pdf.pivot_table(index="disaster", columns="split_official", values="pair_id", aggfunc="size", fill_value=0))
lab = b[b.cls >= 0]; pri = lab.groupby(["split_official", "cls"]).size().unstack(fill_value=0); pri = pri.div(pri.sum(1), axis=0); pri.columns = CLASSES; display((100 * pri).round(1))
tv = 0.5 * np.abs(pri.loc["test"].to_numpy() - pri.loc["hold"].to_numpy()).sum(); print(f"distance en variation totale entre les priors du test et du hold : {tv:.3f}")
if tv > 0.03: PROBLEMS.append(("test et hold n'ont pas la même distribution", f"distance {tv:.3f} (no-damage {100*pri.loc['test','no-damage']:.1f} % vs {100*pri.loc['hold','no-damage']:.1f} %)", "comparer test et hold avec le macro-F1 à priors uniformes, pas le macro-F1 brut"))
# (c) la catastrophe détermine-t-elle la classe ? ------------------------------------------------------------------------------------------
V = shortcuts.cramers_v(lab.disaster, lab.cls); conc = shortcuts.class_concentration(lab); print(f"\\nV de Cramér catastrophe x classe = {V:.2f}  (0 = indépendantes, 1 = la catastrophe détermine la classe)"); display((100 * conc).round(1))
dist = lab.groupby(["disaster", "cls"]).size().unstack(fill_value=0); dist.columns = CLASSES; dist_sh = dist.div(dist.sum(1), axis=0)
degen = dist_sh.index[(dist_sh.max(1) > 0.95)].tolist()
print("catastrophes quasi mono-classe (> 95 % d'une seule classe) :", degen)
for k in CLASSES[1:3]:
    if conc.loc[k, "top-3"] > 0.8: PROBLEMS.append((f"« {k} » concentrée dans quelques catastrophes", f"{100*conc.loc[k,'top-3']:.0f} % dans les 3 premières catastrophes ({100*conc.loc[k,'top-1']:.0f} % dans la première)", "risque de raccourci « contexte -> classe » : évaluer PAR catastrophe, comparer aux références sans pixels, essayer MATCH_ALPHA>0 en 02"))
if degen: PROBLEMS.append(("catastrophes quasi mono-classe", ", ".join(f"{d} ({100*dist_sh.loc[d].max():.1f} % {dist_sh.loc[d].idxmax()})" for d in degen), "peu d'information sur les classes de dégât dans ces catastrophes ; leur macro-F1 par catastrophe n'est pas interprétable"))
# (d) références sans pixels (catastrophe seule, géométrie seule) : le plancher à dépasser --------------------------------------------------
SC = shortcuts.shortcut_report(lab[lab.split_official == "train"], lab[lab.split_official == "test"]); print("\\nRéférences SANS regarder les pixels (apprises sur train, évaluées sur le test naturel) :"); display(SC.round(3))
if SC["macro-F1"].max() > 0.30: PROBLEMS.append(("raccourcis disponibles sans pixels", f"macro-F1 test = {SC['macro-F1'].max():.2f} avec {SC['macro-F1'].idxmax()}", "tout modèle doit dépasser nettement ce plancher ET être évalué par catastrophe (notebook 08)"))
SC.to_csv(f"{OUT}/01_references_sans_pixels.csv")
'''))
c.append(code('''
# (e) filtre « paires douteuses » : qui est retiré ? (train uniquement) ------------------------------------------------------------------------
bad_set = set((q.loc[q.bad_pair == 1, "part"] + "/" + q.loc[q.bad_pair == 1, "pair_id"]))
lab = lab.assign(bad=(lab.part + "/" + lab.pair_id).isin(bad_set)); trl = lab[lab.split_official == "train"]
rm_cls = trl.groupby("cls").bad.mean(); rm_dis = trl.groupby("disaster").bad.mean().sort_values(ascending=False)
print("part des bâtiments d'entraînement retirés par le filtre, par classe :", {CLASSES[k]: f"{100*v:.1f} %" for k, v in rm_cls.items()})
print("par catastrophe :", {d: f"{100*v:.0f} %" for d, v in rm_dis.items()})
if rm_dis.max() > 0.25: PROBLEMS.append(("le filtre de qualité vide certaines catastrophes", f"{rm_dis.index[0]} : {100*rm_dis.iloc[0]:.0f} % des bâtiments d'entraînement retirés", "vérifier que cette catastrophe garde assez d'exemples par classe ; le seuil de décalage (12 px) peut confondre mauvais recalage et parallaxe (angle hors-nadir élevé)"))
# (f) écart de dates avant/après : changements sans rapport avec la catastrophe -------------------------------------------------------------
g_ = lab.merge(pdf[["part", "pair_id", "gap_days"]], on=["part", "pair_id"]); gtab = g_.groupby("cls").gap_days.agg(["median", lambda x: (x > 365).mean(), lambda x: (x > 730).mean()]); gtab.index = CLASSES; gtab.columns = ["écart médian (jours)", "part > 1 an", "part > 2 ans"]; display(gtab.round(2))
gd = g_.groupby("disaster").gap_days.agg(["median", lambda x: (x > 365).mean()]); gd.columns = ["écart médian (jours)", "part > 1 an"]; display(gd.sort_values("part > 1 an", ascending=False).round(2))
gm = g_[g_.disaster == g_.disaster.value_counts().index[0]]
for dname in gd.index[gd["part > 1 an"] > 0.5]: PROBLEMS.append((f"{dname} : image « avant » très ancienne", f"{100*gd.loc[dname,'part > 1 an']:.0f} % des bâtiments avec plus d'un an d'écart (médiane {gd.loc[dname,'écart médian (jours)']:.0f} j)", "des changements sans rapport (végétation, constructions, saison) ressemblent à des dégâts : bruit d'étiquettes attendu pour les classes minor/major"))
# (g) bilan ---------------------------------------------------------------------------------------------------------------------------------------
print("\\n" + "=" * 100 + "\\nPROBLÈMES DÉTECTÉS (calculés) :")
for i, (t, d, a) in enumerate(PROBLEMS, 1): print(f"{i}. {t}\\n   constat : {d}\\n   action  : {a}")
json.dump([{"problème": t, "constat": d, "action": a} for t, d, a in PROBLEMS], open(f"{OUT}/dataset_problems.json", "w"), indent=1, ensure_ascii=False)
'''))
c.append(md("""
## 8. Synthèse et décisions pour la construction du dataset
Le résumé ci-dessous est enregistré dans `analysis_summary.json` ; le notebook 02 le relit pour appliquer les mêmes seuils.
"""))
c.append(code('''
bad_ids = (q.loc[q.bad_pair == 1, "part"] + "/" + q.loc[q.bad_pair == 1, "pair_id"]).tolist()   # clé « part/pair_id »
summary = {
    "n_pairs": int(len(pdf)), "n_buildings_labeled": int((bdf.cls >= 0).sum()),
    "class_counts": {CLASSES[k]: int(cnt.get(k, 0)) for k in range(4)},
    "imbalance_ratio": float(cnt.max() / cnt.min()),
    "median_area_by_class": {CLASSES[k]: float(bb[bb.cls == k].area.median()) for k in range(4)},
    "share_area_lt25_by_class": {CLASSES[k]: float((bb[bb.cls == k].area < 25).mean()) for k in range(4)},
    "bad_pair_thresholds": {"shift_px": SHIFT, "cloud": CLOUD, "dark": DARK}, "bad_pairs": bad_ids,
    "min_area_train": 25,
}
json.dump(summary, open(f"{OUT}/analysis_summary.json", "w"), indent=1)
print(f"Classes : {summary['class_counts']}  (rapport max/min = {summary['imbalance_ratio']:.1f})")
print(f"Aire médiane par classe (px²) : { {k: round(v) for k, v in summary['median_area_by_class'].items()} }")
print(f"Paires douteuses écartées de l'entraînement : {len(bad_ids)} ({len(bad_ids)/len(q):.1%})")
print("\\nCONSTATS pour le rapport :")
print("- Déséquilibre fort : no-damage domine ; minor/major/destroyed sont rares -> macro-F1, balanced accuracy, plafonds par classe en entraînement.")
print("- minor vs major : ambigus visuellement (voir 01_exemples.png) -> audit d'étiquettes en 02 + perte ordinale pour les modèles.")
print("- Petits bâtiments : peu de pixels, étiquettes moins fiables -> filtre d'aire en entraînement, masque + contexte dans les vignettes.")
print("- Catastrophes différentes (vent, eau, feu...) : signes de dégâts différents -> évaluation par catastrophe, leave-one-disaster-out.")
'''))
save("notebooks/01_analyse_dataset.ipynb", c)

# ============================================================== 02 : CONSTRUCTION DU DATASET
c = []
c.append(md("""
# 02 — Construire le dataset préparé
Ce notebook transforme xBD brut en un **dataset de vignettes propre, documenté et figé** : `pre.npy`, `post.npy`, `mask.npy`, `meta.csv`, `desc.npy`, `info.json`.

**Principes (à citer dans le rapport) :**
1. **Split au niveau de l'image** (jamais du bâtiment) : aucune image n'a de bâtiments à la fois dans train et val. `test` et `hold` sont les splits officiels xBD, intacts.
2. **Nettoyage uniquement sur `train`.** Validation/test gardent leur distribution naturelle et toutes leurs difficultés.
3. **Classes faibles (minor / major)** traitées par : plafonds par classe, retrait des paires mal recalées ou nuageuses, retrait des polygones minuscules,
   *vignette avec contexte + masque du bâtiment*, **audit des étiquettes** (changement de pixels + validation croisée « confident learning »),
   et variantes d'étiquettes (4 classes officielles, 3 classes, binaire).
4. Chaque choix est écrit dans `info.json` pour la reproductibilité.
"""))
c.append(code(SETUP))
c.append(code('''
# ---- Paramètres (modifiables) ----------------------------------------------------------------------------------
SIZE, PAD, SEED, VAL_FRAC = (64, 0.5, 42, 0.12) if QUICK else (96, 0.5, 42, 0.12)
CAPS = {"train_per_class": 300 if QUICK else 20000, "val": 600 if QUICK else 15000, "test": 600 if QUICK else 25000, "hold": 600 if QUICK else 25000}
MIN_AREA_TRAIN = 25.0        # px² : polygones plus petits écartés de l'entraînement
MATCH_ALPHA = float(os.environ.get("MATCH_ALPHA", "0"))   # 0 = no-damage échantillonné au hasard (défaut, comme le dataset déjà publié) ; 0.5-1 = réparti comme les bâtiments endommagés par catastrophe (voir 01 §7)
DROP_BAD_PAIRS_TRAIN = True  # paires nuageuses / mal recalées (voir notebook 01), écartées de l'entraînement seulement
DATA = config.prepared_dir(for_write=True)
print(DATA, SIZE, CAPS)
'''))
c.append(md("## 1. Catalogue et split figé (au niveau image)"))
c.append(code('''
root = config.xbd_root()
pairs = io.list_pairs(root, max_pairs=90 if QUICK else None, seed=SEED)
pdf, bdf = catalog.build_catalogs(pairs)
pdf["split"] = sampling.assign_split(pdf, VAL_FRAC, SEED)
summ_path = f"{OUT}/analysis_summary.json"
bad = set(json.load(open(summ_path))["bad_pairs"]) if os.path.exists(summ_path) else set()
pdf["bad_pair"] = (pdf.part + "/" + pdf.pair_id).isin(bad).astype(int)
print("paires douteuses connues (notebook 01) :", len(bad), "" if bad else "(lancez 01 pour les obtenir)")
b = bdf.merge(pdf[["part", "pair_id", "split", "bad_pair"]], on=["part", "pair_id"])
leak = {s: set(zip(pdf.loc[pdf.split == s, "part"], pdf.loc[pdf.split == s, "pair_id"])) for s in ("train", "val", "test", "hold")}
assert not any(leak[a] & leak[c_] for a in leak for c_ in leak if a < c_), "fuite : une image est dans deux splits"
print("OK : aucune image commune entre train / val / test / hold")
display(pdf.groupby(["split"]).agg(images=("pair_id", "size"), batiments=("n_buildings", "sum")).T)
display(pdf.pivot_table(index="disaster", columns="split", values="pair_id", aggfunc="size", fill_value=0))
'''))
c.append(md("## 2. Sélection des bâtiments (filtres et plafonds, TRAIN uniquement)"))
c.append(code('''
btr = b[~((b.split == "train") & (b.bad_pair == 1) & DROP_BAD_PAIRS_TRAIN)]
sel = sampling.select_buildings(btr, CAPS, MIN_AREA_TRAIN, SEED, match_alpha=MATCH_ALPHA)
nat = b[b.cls >= 0].groupby(["split", "cls"]).size().unstack(fill_value=0); nat.columns = CLASSES
new = sel.groupby(["split", "cls"]).size().unstack(fill_value=0); new.columns = CLASSES
print("Distribution naturelle (avant sélection) :"); display(nat)
print("Dataset préparé (après sélection) :"); display(new)
print("-> train : plafonné/équilibré ; val/test/hold : distribution naturelle conservée.")
trs = sel[sel.split == "train"]; ct = trs.groupby(["disaster", "cls"]).size().unstack(fill_value=0); ct.columns = CLASSES
print(f"Train sélectionné par catastrophe (MATCH_ALPHA = {MATCH_ALPHA}) :"); display(ct)
print(f"V de Cramér catastrophe x (endommagé ou non) dans le train sélectionné : {__import__('xbdp.shortcuts', fromlist=['x']).cramers_v(trs.disaster, trs.cls > 0):.2f}  (plus bas = moins de raccourci via la catastrophe)")
'''))
c.append(md("## 3. Extraction des vignettes (avant, après, masque) avec contexte"))
c.append(code('''
info_pairs = {(p["part"], p["id"]): p for p in pairs}
t0 = time.time()
sel = crops.build_prepared(sel, info_pairs, DATA, size=SIZE, pad=PAD, min_side=24)
print(f"[{time.time()-t0:.0f}s]")
'''))
c.append(md("""
## 4. Audit des étiquettes d'entraînement
Deux signaux indépendants, **uniquement sur `train`** :
* **Changement de pixels** (`chg`) : un bâtiment *major/destroyed* où rien n'a changé, ou un *no-damage* avec un énorme changement (décalage, ombre), est douteux.
* **Validation croisée « confident learning »** : un modèle classique (descripteurs + gradient boosting) prédit chaque exemple *sans l'avoir vu*
  (folds groupés par image) ; si une autre classe est nettement plus probable que l'étiquette, l'exemple est suspect.
"""))
c.append(code('''
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
P_pre = np.load(f"{DATA}/pre.npy", mmap_mode="r"); P_post = np.load(f"{DATA}/post.npy", mmap_mode="r"); P_mask = np.load(f"{DATA}/mask.npy", mmap_mode="r")
t0 = time.time()
D = descriptors.describe(P_pre, P_post, P_mask)                     # (N, 702) pour TOUTES les vignettes
np.save(f"{DATA}/desc.npy", D.astype(np.float16)); print("descripteurs", D.shape, f"[{time.time()-t0:.0f}s]")
tr = np.where(sel.split == "train")[0]
sel["suspect_chg"] = 0
sel.loc[sel.index[tr], "suspect_chg"] = audit.change_audit(sel.iloc[tr]).values
oof = np.zeros((len(tr), 4))
gkf = GroupKFold(n_splits=3 if QUICK else 5)
for f, (a, v) in enumerate(gkf.split(tr, groups=(sel.part + "/" + sel.pair_id).values[tr])):
    m = HistGradientBoostingClassifier(max_iter=60 if QUICK else 150, learning_rate=0.1, random_state=SEED).fit(D[tr[a]], sel.cls.values[tr[a]])
    tmp = np.zeros((len(v), 4)); tmp[:, m.classes_] = m.predict_proba(D[tr[v]]); oof[v] = tmp      # (pas d'indexation chaînée : elle écrirait dans une copie)
flag, alt = audit.confident_suspects(oof, sel.cls.values[tr])
sel["suspect_oof"] = 0; sel.loc[sel.index[tr], "suspect_oof"] = flag.astype(int)
sel["suspect"] = ((sel.suspect_chg == 1) | (sel.suspect_oof == 1)).astype(int)
rep = sel[sel.split == "train"].groupby("cls")[["suspect_chg", "suspect_oof", "suspect"]].mean().round(3); rep.index = CLASSES
print("part de suspects par classe (train) :"); display(rep)
print(f"suspects : {sel[sel.split=='train'].suspect.mean():.1%} du train  [{time.time()-t0:.0f}s au total]")
'''))
c.append(md("""
## 5. Variantes d'étiquettes
`cls` = 4 classes officielles (évaluation principale). `y3` et `y2` sont des *variantes documentées* pour des expériences complémentaires
(ne jamais présenter leurs scores comme ceux des 4 classes) : `y3` = intact / endommagé (minor+major) / détruit ; `y2` = intact / endommagé.
"""))
c.append(code('''
sel["y3"] = sel.cls.map({0: 0, 1: 1, 2: 1, 3: 2}); sel["y2"] = (sel.cls >= 1).astype(int)
info = {"size": SIZE, "pad": PAD, "seed": SEED, "val_frac": VAL_FRAC, "caps": CAPS, "min_area_train": MIN_AREA_TRAIN,
        "drop_bad_pairs_train": DROP_BAD_PAIRS_TRAIN, "match_alpha": MATCH_ALPHA, "n": int(len(sel)), "classes": CLASSES,
        "layout": "pre.npy/post.npy (N,S,S,3) uint8 RGB ; mask.npy (N,S,S) uint8 0/255 ; desc.npy (N,702) float16 ; meta.csv (colonne row = index)",
        "notes": "split au niveau image ; nettoyage train uniquement ; test/hold officiels non modifiés ; suspects = suspect_chg | suspect_oof"}
crops.save_prepared_meta(sel, DATA, info)
pdf.to_csv(f"{DATA}/pairs_split.csv", index=False)       # split par image (utilisé par le notebook ViT-UNet)
from xbdp.prepared import Prepared
Pp = Prepared(DATA); print(len(Pp), "vignettes rechargées ; splits :", Pp.meta.split.value_counts().to_dict())
for s in ("train", "val", "test", "hold"):
    print(f"  {s:5s}: {len(Pp.index(s)):>7,}   (train propre : {len(Pp.index('train', clean=True)):,})" if s == "train" else f"  {s:5s}: {len(Pp.index(s)):>7,}")
'''))
c.append(md("## 6. Contrôles visuels : exemples par classe, suspects, changement de pixels"))
c.append(code('''
import cv2
rng = np.random.default_rng(1)
fig, ax = plt.subplots(4, 8, figsize=(16, 8.4))
tr_m = Pp.meta[Pp.meta.split == "train"]
for k in range(4):
    rows = tr_m[(tr_m.cls == k) & (tr_m.suspect == 0)]
    for j in range(4):
        r = int(rows.iloc[int(rng.integers(len(rows)))].row)
        for t, arr in ((0, Pp.pre), (1, Pp.post)):
            im = np.array(arr[r]).copy(); m = np.array(Pp.mask[r]); cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cn, -1, (255, 255, 0), 1); ax[k, 2*j+t].imshow(im); ax[k, 2*j+t].axis("off")
        ax[k, 2*j].set_title(CLASSES[k], fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig/02_exemples.png"); plt.show()
sus = tr_m[tr_m.suspect == 1]
if len(sus):
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
    for j in range(min(8, len(sus))):
        r = sus.iloc[j]
        ax[0, j].imshow(np.array(Pp.pre[int(r.row)])); ax[1, j].imshow(np.array(Pp.post[int(r.row)])); ax[0, j].set_title(f"étiq. {CLASSES[int(r.cls)]}", fontsize=8)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    plt.suptitle("Exemples d'étiquettes suspectes (train)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/02_suspects.png"); plt.show()
plt.figure(figsize=(6, 3.5)); plt.boxplot([tr_m[tr_m.cls == k].chg for k in range(4)], showfliers=False); plt.xticks(range(1, 5), CLASSES); plt.title("Changement de pixels dans le bâtiment, par classe (train)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/02_chg.png"); plt.show()
'''))
c.append(md("""
## 7. Publier le dataset
* Taille : voir `du -sh` ci-dessous. Sur Kaggle : *Save Version → Save & Run All*, puis dans la page du notebook : **Output → New Dataset**, nom suggéré `xbd-prepared`.
* Les notebooks suivants le retrouvent automatiquement (`/kaggle/working/xbd_prepared` ou `/kaggle/input/.../xbd_prepared`), ou via `XBD_PREPARED`.
* Licence : xBD est CC BY-NC-SA 4.0 -> le dataset dérivé doit garder la même licence, citer Gupta et al. (2019) et xview2.org.
"""))
c.append(code('''
import subprocess; print(subprocess.run(["du", "-sh", DATA], capture_output=True, text=True).stdout)
'''))
save("notebooks/02_construire_dataset.ipynb", c)
