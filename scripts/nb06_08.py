from nbbuild import md, code, save, SETUP, LOAD

TORCH_SETUP = '''
import torch
from xbdp import nets, train, seg
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device :", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "(CPU : lent, activez le GPU Kaggle)")
'''

# ============================================================== 06 : fine-tuning d'encodeurs siamois (ViT-S, ViT-B, ConvNeXt-T)
c = []
c.append(md("""
# 06 — Fine-tuning d'un encodeur siamois (ViT-S, ViT-B ou ConvNeXt-T) pour classer un bâtiment
Le **même** notebook entraîne les trois familles ; on choisit avec la variable `ARCH` :

| `ARCH` | encodeur | pré-entraînement | rôle dans l'ensemble |
|---|---|---|---|
| `vits16` | ViT-S/16 (22 M) | DINO, auto-supervisé | modèle de référence |
| `vitb16` | ViT-B/16 (86 M) | DINO, auto-supervisé | plus de capacité (≈ 3x plus lent) |
| `convnext_tiny` | ConvNeXt-T (28 M) | ImageNet supervisé | **famille convolutive** : erreurs différentes de celles des ViT -> bon candidat pour l'ensemble |

L'encodeur est **partagé** entre la vignette *avant* et la vignette *après* ; seuls les derniers blocs et la tête sont entraînés.
Choix de conception (à justifier dans le rapport) :
* **pooling masqué** : moyenne des positions *dans le bâtiment* + représentation globale, pour regarder le bon objet ;
* tête sur `[avant, après, |après-avant|, avant*après]` ;
* **perte ordinale** : entropie croisée (lissage) + coût attendu |classe prédite - vraie classe| (minor↔major coûte moins que no-damage↔destroyed) ;
* **EMA** des poids et **LLRD** (taux d'apprentissage plus faible pour les premières couches) : le log du notebook v1 montrait un sur-apprentissage
  après l'époque 4 (perte d'entraînement qui baisse, macro-F1 de validation qui stagne) ; ces deux réglages stabilisent la fin de l'entraînement ;
* augmentations : 8 symétries du carré communes aux deux dates + variation de luminosité *indépendante* avant/après ; **TTA** à l'inférence ;
* sélection de l'époque sur le macro-F1 de **validation** (jamais le test) ; **reprise** : une graine déjà calculée n'est pas refaite ; **garde-fou de temps** (`BUDGET_HOURS`).

Chaque exécution sauvegarde `probs/<TAG>_s<graine>_{val,test,hold}.npy` ; le notebook **08** les rassemble (ensembles, calibration, comparaison finale).
Les réglages par défaut sont des **points de départ** : à ajuster sur la validation, puis à documenter (journal `experiments.jsonl`).
Pour un plan complet sur Kaggle : lancer ce notebook trois fois (`ARCH=vits16 SEEDS=42,1337,7`, `ARCH=vitb16 SEEDS=42`, `ARCH=convnext_tiny SEEDS=42,1337`).
"""))
c.append(code(SETUP)); c.append(code(LOAD)); c.append(code(TORCH_SETUP))
c.append(code('''
from xbdp import experiment
os.environ.setdefault("CLEAN", "1")
ARCH = "tiny" if QUICK else os.environ.get("ARCH", "vits16")
PRESETS = {   # points de départ (à régler sur la VALIDATION)
    "vits16":        dict(tag="vitS",  bs=64, epochs=8, lr_enc=5e-5, unfreeze=4, layer_decay=0.85, ema=0.999, patience=3),
    "vitb16":        dict(tag="vitB",  bs=32, epochs=6, lr_enc=3e-5, unfreeze=4, layer_decay=0.85, ema=0.999, patience=2),
    "convnext_tiny": dict(tag="cnxtT", bs=64, epochs=8, lr_enc=1e-4, unfreeze=8, layer_decay=0.85, ema=0.999, patience=3),
    "tiny":          dict(tag="tiny",  bs=32, epochs=1, lr_enc=5e-5, unfreeze=2, layer_decay=0.85, ema=0.9,   patience=1),
}
CFG = dict(PRESETS[ARCH])
for env, key, cast in (("EPOCHS", "epochs", int), ("BS", "bs", int), ("LR_ENC", "lr_enc", float), ("UNFREEZE", "unfreeze", int),
                       ("LAYER_DECAY", "layer_decay", float), ("EMA", "ema", float), ("PATIENCE", "patience", int), ("TAG", "tag", str)):
    if os.environ.get(env): CFG[key] = cast(os.environ[env])
IMG = 64 if QUICK else int(os.environ.get("IMG", "224"))
SEEDS = (42,) if QUICK else tuple(int(s) for s in os.environ.get("SEEDS", "42,1337,7").split(","))
TTA = 3 if QUICK else int(os.environ.get("TTA", "3"))                       # 3 = identité + 2 retournements ; 8 = 8 symétries (x2.7 plus long)
BUDGET_H = float(os.environ.get("BUDGET_HOURS", "8"))                          # marge de sécurité sous la limite de session Kaggle
NW = int(os.environ.get("NUM_WORKERS", "2" if QUICK else "3"))
tr_idx = P.index("train", clean=True) if os.environ["CLEAN"] == "1" else tr
ds_tr, ds_va = train.CropDS(P, tr_idx, augment=True, preload=not QUICK), train.CropDS(P, va, preload=not QUICK)
ds_te, ds_ho = train.CropDS(P, te), train.CropDS(P, P.index("hold"))
TAG = CFG["tag"]
print(f"ARCH={ARCH} TAG={TAG} IMG={IMG} SEEDS={SEEDS} TTA={TTA} budget={BUDGET_H} h | {CFG}")
print(f"train {len(ds_tr):,} ({'propre' if os.environ['CLEAN']=='1' else 'complet'}) | val {len(ds_va):,} | test {len(ds_te):,} | hold {len(ds_ho):,}")
# test de fumée : une passe avant/arrière sur 4 exemples (détecte immédiatement une erreur de forme)
net = nets.SiameseViT(arch=ARCH, img_size=IMG, unfreeze_last=2, pretrained=not QUICK).to(device)
xb = [torch.stack(z) for z in zip(*[ds_tr[i][:3] for i in range(4)])]; pre_, post_, mask_ = train.to_float(*xb, device)
out = net(pre_, post_, mask_); assert out.shape == (4, 4), out.shape
train.ordinal_ce(out.float(), torch.tensor([0, 1, 2, 3], device=device)).backward(); print("test de fumée OK, logits", tuple(out.shape)); del net
'''))
c.append(md("## 1. Entraînement (une ou plusieurs graines ; reprise automatique)"))
c.append(code('''
os.makedirs(f"{OUT}/ckpt", exist_ok=True); os.makedirs(f"{OUT}/probs", exist_ok=True)
LOG = experiment.ExperimentLog(f"{OUT}/experiments.jsonl"); FP = experiment.split_fingerprint(P.meta); print("empreinte du split :", FP)
HIST, PV, PT, PH = {}, {}, {}, {}; T0 = time.time()
for seed in SEEDS:
    name = f"{TAG}_s{seed}"; files = [f"{OUT}/probs/{name}_{k}.npy" for k in ("val", "test", "hold")]
    if all(os.path.exists(f) for f in files):
        print(f"{name} : déjà calculé -> reprise"); PV[seed], PT[seed], PH[seed] = (np.load(f) for f in files); continue
    left = BUDGET_H * 60 - (time.time() - T0) / 60
    if left < 20: print(f"budget de temps épuisé ({BUDGET_H} h) : graines restantes non entraînées"); break
    t0 = time.time(); train.seed_all(seed)
    net = nets.SiameseViT(arch=ARCH, img_size=IMG, unfreeze_last=CFG["unfreeze"], pretrained=not QUICK).to(device)
    print(f"{name} : {sum(p.numel() for p in net.parameters() if p.requires_grad)/1e6:.1f} M paramètres entraînés")
    net, HIST[seed] = train.fit_classifier(net, ds_tr, ds_va, epochs=CFG["epochs"], bs=CFG["bs"], lr_enc=CFG["lr_enc"], ema_decay=CFG["ema"],
                                          layer_decay=CFG["layer_decay"], patience=CFG["patience"], num_workers=NW, tag=name, max_minutes=max(5.0, left - 25))
    PV[seed], PT[seed], PH[seed] = (train.predict_proba(net, d, tta=TTA, num_workers=NW) for d in (ds_va, ds_te, ds_ho))
    torch.save(net.state_dict(), f"{OUT}/ckpt/{name}.pt")
    evaluate(name, PV[seed].argmax(1), PT[seed].argmax(1), PV[seed], PT[seed]); np.save(files[2], PH[seed])
    h = pd.DataFrame(HIST[seed]); LOG.log(name, {**CFG, "arch": ARCH, "img": IMG, "tta": TTA, "seed": seed, "clean": os.environ["CLEAN"], "split_md5": FP},
                                         {"best_val_macro_f1": float(h.macro_f1.max()), "best_epoch": int(h.macro_f1.idxmax()) + 1, "test_macro_f1": RESULTS[-1]["test macro-F1"]}, time.time() - t0)
    print(f"[{(time.time()-t0)/60:.0f} min]"); del net; torch.cuda.empty_cache()
'''))
c.append(md("## 2. Ensemble de graines et courbes d'apprentissage"))
c.append(code('''
assert PV, "aucune graine disponible"
pv, pt = np.mean(list(PV.values()), 0), np.mean(list(PT.values()), 0)
evaluate(f"{TAG} (moyenne des {len(PV)} graine(s))", pv.argmax(1), pt.argmax(1))        # pas de fichier : le notebook 08 recalcule les moyennes par famille
if HIST:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for s, hs in HIST.items():
        h = pd.DataFrame(hs); ax[0].plot(h.epoch, h.loss, label=f"graine {s}"); ax[1].plot(h.epoch, h.macro_f1, label=f"graine {s}")
    ax[0].set_title("perte d'entraînement"); ax[1].set_title("macro-F1 de validation (modèle EMA)"); ax[0].legend(); plt.tight_layout(); plt.savefig(f"{OUT}/fig/06_courbes_{TAG}.png"); plt.show()
pd.DataFrame(RESULTS).to_csv(f"{OUT}/results_06_{TAG}.csv", index=False); display(pd.DataFrame(RESULTS).round(4))
'''))
c.append(md("## 3. Analyse : par classe, par catastrophe, intervalle de confiance"))
c.append(code('''
yt = y_all[te]; pred = pt.argmax(1)
lo, hi = metrics.bootstrap_ci(yt, pred, group[te], n=200 if QUICK else 500)
print(f"test macro-F1 = {metrics.scores(yt, pred)['macro_f1']:.4f}  IC95 % (rééchantillonnage des images) [{lo:.4f} ; {hi:.4f}]")
display(metrics.per_class(yt, pred).round(3)); display(metrics.by_group(yt, pred, disaster[te], min_n=30).round(3))
cm = metrics.conf(yt, pred); plt.figure(figsize=(5.2, 4.4)); plt.imshow(cm, cmap="Blues", vmin=0, vmax=1); plt.xticks(range(4), CLASSES, rotation=30); plt.yticks(range(4), CLASSES); plt.grid(False)
for i in range(4):
    for j in range(4): plt.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black")
plt.title(f"Confusion (test, normalisée par ligne) — {TAG}"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/06_confusion_{TAG}.png"); plt.show()
print("Le hold officiel n'est PAS lu ici : il est rapporté une seule fois, pour le modèle final, dans le notebook 08.")
'''))
save("notebooks/06_finetune_siamois.ipynb", c)

# ============================================================== 07 : ViT + U-Net
c = []
c.append(md("""
# 07 — ViT + U-Net : de la classification de bâtiments à la **carte de dégâts** de la scène
Architecture (module spécialisé du cours : segmentation) :
* **Encodeur ViT-S/16 DINO siamois** : l'image avant et l'image après passent par le même ViT ; on récupère les cartes de caractéristiques de **4 blocs** (3, 6, 9, 11), fusionnées par `[avant, après, |après-avant|]` -> information de changement multi-niveaux (1/16 de la résolution).
* **Décodeur U-Net** : quatre étages de remontée avec *skip connections* issues d'une petite branche CNN sur les 6 canaux (avant+après) aux résolutions 1/1, 1/2, 1/4, 1/8 -> contours précis des bâtiments.
* **Sortie** : 5 classes par pixel (fond, no-damage, minor, major, destroyed). Entraînement sur des **tuiles 224×224** (70 % centrées sur un bâtiment endommagé), perte = entropie croisée pondérée (ignore les bâtiments non étiquetés) + Dice.
* **Inférence** : fenêtres glissantes recouvrantes sur l'image 1024×1024. Le dégât d'un bâtiment = classe la plus probable (parmi 1..4) en moyenne dans son polygone, ce qui donne un **macro-F1 par bâtiment** comparable à celui du classifieur.
Nécessite un GPU. Données : images brutes xBD + `pairs_split.csv` du dataset préparé (même split par image qu'en 02).
"""))
c.append(code(SETUP)); c.append(code(TORCH_SETUP))
c.append(code('''
PD = config.prepared_dir()
split_df = pd.read_csv(f"{PD}/pairs_split.csv"); key = {(r.part, r.pair_id): (r.split, int(r.bad_pair)) for r in split_df.itertuples()}
allp = io.list_pairs(config.xbd_root(), max_pairs=60 if QUICK else None)
for p in allp: p["split"], p["bad"] = key.get((p["part"], p["id"]), (None, 0))
tr_pairs = [p for p in allp if p["split"] == "train" and not p["bad"]]; va_pairs = [p for p in allp if p["split"] == "val"]
te_pairs = [p for p in allp if p["split"] == "test"]
ARCH = "tiny" if QUICK else os.environ.get("ARCH", "vits16")
EPOCHS, BS, TILES = (1, 4, 16) if QUICK else (int(os.environ.get("EPOCHS", "6")), int(os.environ.get("BS", "8")), int(os.environ.get("TILES", "3000")))
print(f"paires : train {len(tr_pairs)} | val {len(va_pairs)} | test {len(te_pairs)} | {TILES} tuiles/époque, {EPOCHS} époques, batch {BS}")
# test de fumée : formes + perte
net = nets.ViTUNet(arch=ARCH, unfreeze_last=2).to(device)
a = torch.rand(2, 3, 224, 224, device=device); out = net(a, a); assert out.shape == (2, 5, 224, 224), out.shape
tgt = torch.randint(0, 5, (2, 224, 224), device=device); tgt[0, :10] = 255; print("test de fumée OK", tuple(out.shape), "perte", float(seg.seg_loss(out, tgt))); del net
'''))
c.append(md("## 1. Entraînement"))
c.append(code('''
train.seed_all(42); os.makedirs(f"{OUT}/ckpt", exist_ok=True)
net = nets.ViTUNet(arch=ARCH, unfreeze_last=4).to(device)
print(f"{sum(p.numel() for p in net.parameters() if p.requires_grad)/1e6:.1f} M paramètres entraînés")
ds = seg.SegPairs(tr_pairs, tile=224, n_tiles=TILES, p_dmg=0.7, train=True)
t0 = time.time()
net, hist = seg.fit_seg(net, ds, va_pairs, epochs=EPOCHS, bs=BS, num_workers=2 if QUICK else 4, val_pairs_n=4 if QUICK else 40)
torch.save(net.state_dict(), f"{OUT}/ckpt/vit_unet.pt"); print(f"[{(time.time()-t0)/60:.0f} min]")
h = pd.DataFrame(hist); display(h.round(4))
'''))
c.append(md("## 2. Évaluation sur le test officiel (par bâtiment) et cartes de dégâts"))
c.append(code('''
NTEST = 3 if QUICK else int(os.environ.get("NTEST_PAIRS", "300"))
sub_te = te_pairs[:: max(1, len(te_pairs) // NTEST)][:NTEST]
s, yt, yp = seg.evaluate_scenes(net, sub_te, device)
print(f"ViT-UNet, test ({len(sub_te)} scènes, {len(yt):,} bâtiments) : macro-F1 par bâtiment = {s['macro_f1']:.4f} | bal-acc {s.get('bal_acc', 0):.4f} | IoU localisation = {s['loc_iou']:.3f}")
np.save(f"{OUT}/probs/unet_buildings_test_y.npy", yt); np.save(f"{OUT}/probs/unet_buildings_test_pred.npy", yp)
display(metrics.per_class(yt, yp).round(3))
pd.DataFrame([{"modèle": "vit_unet (par bâtiment)", **{k: v for k, v in s.items()}, "scènes": len(sub_te)}]).to_csv(f"{OUT}/results_07_unet.csv", index=False)
'''))
c.append(code('''
n = min(3 if QUICK else 4, len(sub_te)); fig, ax = plt.subplots(n, 4, figsize=(16, 4 * n)); ax = np.atleast_2d(ax)
for r, p in enumerate(sub_te[:: max(1, len(sub_te) // n)][:n]):
    pre, post = io.read_rgb(p["pre"]), io.read_rgb(p["post"]); tgt, _ = seg.rasterize(io.read_json(p["label_post"])["features"]["xy"], *post.shape[:2])
    prob = seg.predict_scene(net, pre, post, device=device)
    gt = np.zeros_like(prob); [gt.__setitem__(k, (tgt == k).astype(np.float16)) for k in range(5)]
    for a_, im, ttl in zip(ax[r], (pre, post, seg.render_damage_map(post, prob), seg.render_damage_map(post, gt)), ("avant", "après", "prédiction ViT-UNet", "vérité terrain")):
        a_.imshow(im); a_.set_title(f"{p['id']} — {ttl}", fontsize=8); a_.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/fig/07_cartes.png"); plt.show()
print("Légende : vert = no-damage, jaune = minor, orange = major, rouge = destroyed")
'''))
save("notebooks/07_vit_unet_segmentation.ipynb", c)

# ============================================================== 08 : évaluation finale
c = []
c.append(md("""
# 08 — Évaluation finale : ensembles, calibration, comparaison statistique, analyse d'erreurs, limites
Rassemble les probabilités sauvegardées par les notebooks 03 à 06 (`OUT/probs`, + dossiers listés dans `PROBS_DIRS` si les notebooks ont tourné dans des sessions différentes :
ajoutez leurs sorties comme datasets Kaggle). Tous les modèles sont comparés **de la même façon** : mêmes vignettes de test, macro-F1 + IC à 95 % (rééchantillonnage des images),
macro-F1 sous priors uniformes, balanced accuracy, QWK, ECE.

**Règles de rigueur.**
1. Tout choix (famille d'ensemble, poids, température) se fait sur la **validation** ; le test sert à rapporter, et **tous** les candidats y sont rapportés.
2. Une combinaison *apprise* (sélection gloutonne, empilement) n'est retenue que si son score de validation **hors-échantillon** (groupé par image) dépasse celui du meilleur candidat simple de plus de `MIN_GAIN` (bruit entre graines).
3. Le **hold** officiel n'est lu qu'une fois, pour le modèle final.
4. Aucun chiffre n'est écrit à la main : tout est calculé.
"""))
c.append(code(SETUP)); c.append(code(LOAD))
c.append(code('''
from collections import defaultdict
from xbdp import ensemble, experiment
MIN_GAIN = 0.004
dirs = [f"{OUT}/probs"] + [d for d in os.environ.get("PROBS_DIRS", "").split(",") if d] + glob.glob("/kaggle/input/**/probs", recursive=True)
ho = P.index("hold"); VAL, TEST, HOLD = {}, {}, {}
for d in dirs:
    for f in sorted(glob.glob(f"{d}/*_test.npy")):
        nm = os.path.basename(f)[:-9]
        if nm in TEST or not os.path.exists(f"{d}/{nm}_val.npy"): continue
        pv, pt = np.load(f"{d}/{nm}_val.npy"), np.load(f)
        if len(pt) != len(te) or len(pv) != len(va): print("ignoré (taille différente) :", nm); continue
        VAL[nm], TEST[nm] = pv, pt
        if os.path.exists(f"{d}/{nm}_hold.npy") and len(np.load(f"{d}/{nm}_hold.npy", mmap_mode="r")) == len(ho): HOLD[nm] = np.load(f"{d}/{nm}_hold.npy")
print(len(TEST), "modèles trouvés :", sorted(TEST)); print("avec probabilités du hold :", sorted(HOLD))
yv, yt, gv, gt = y_all[va], y_all[te], group[va], group[te]
from xbdp import shortcuts
M = P.meta.set_index("row"); REF = shortcuts.References().fit(M.loc[P.index("train")])             # références SANS pixels (catastrophe / géométrie), apprises sur le train
for k, v in REF.proba(M.loc[va]).items(): VAL[k] = v
for k, v in REF.proba(M.loc[te]).items(): TEST[k] = v
print("références sans pixels ajoutées :", [k for k in TEST if k.startswith("ref_")])
DEEP_PREFIX = tuple(os.environ.get("DEEP_PREFIX", "vit,cnxt").split(","))
deep = [n for n in TEST if n.startswith(DEEP_PREFIX)]
print("modèles profonds (candidats à l'ensemble) :", deep)
'''))
c.append(md("## 1. Candidats : modèles seuls, moyennes par famille (graines), ensembles"))
c.append(code('''
FAM = defaultdict(list)
for n in deep: FAM[ensemble.family_of(n)].append(n)
UV = {f: ensemble.mean_probs([VAL[n] for n in m]) for f, m in FAM.items()}            # une « unité » = une famille (moyenne de ses graines) ou un modèle seul
UT = {f: ensemble.mean_probs([TEST[n] for n in m]) for f, m in FAM.items()}
UH = {f: ensemble.mean_probs([HOLD[n] for n in m]) for f, m in FAM.items() if all(n in HOLD for n in m)}
print({f: len(m) for f, m in FAM.items()}, "(nombre de graines par famille)")
CV, CT, CH = {}, {}, {}                                                                  # candidats : nom -> probabilités val / test / hold
for n in TEST: CV[n], CT[n] = VAL[n], TEST[n]; CH[n] = HOLD.get(n)
for f, m in FAM.items():
    if len(m) >= 2: CV[f"{f} (moyenne {len(m)} graines)"], CT[f"{f} (moyenne {len(m)} graines)"], CH[f"{f} (moyenne {len(m)} graines)"] = UV[f], UT[f], UH.get(f)
SIMPLE = []                                                                              # candidats non appris (sélectionnables sur la validation)
if len(UV) >= 2:
    k = "ensemble : toutes les familles (poids égaux)"; CV[k], CT[k] = ensemble.mean_probs(list(UV.values())), ensemble.mean_probs(list(UT.values()))
    CH[k] = ensemble.mean_probs(list(UH.values())) if len(UH) == len(UV) else None; SIMPLE.append(k)
SIMPLE += [n for n in CV if n in deep or n.endswith("graines)")]
# combinaisons APPRISES sur la validation : sélection gloutonne et empilement (estimation hors-échantillon groupée par image)
LEARNED, wG, stk = {}, None, None
if len(UV) >= 2:
    wG, _ = ensemble.greedy_ensemble(UV, yv); cvG = ensemble.cv_greedy_score(UV, yv, gv)
    meta, snames, oof = ensemble.fit_stacker(UV, yv, gv); cvS = metrics.scores(yv, oof.argmax(1))["macro_f1"]
    kG, kS = "ensemble : sélection gloutonne (val)", "ensemble : empilement log-régression (val)"
    CV[kG], CT[kG] = ensemble.weighted_probs(UV, wG), ensemble.weighted_probs(UT, wG); CH[kG] = ensemble.weighted_probs(UH, wG) if all(f in UH for f in wG) else None
    CV[kS], CT[kS] = oof, ensemble.stacker_predict(meta, snames, UT); CH[kS] = ensemble.stacker_predict(meta, snames, UH) if len(UH) == len(UV) else None
    LEARNED = {kG: cvG, kS: cvS}; print("poids de la sélection gloutonne :", {f: round(w, 3) for f, w in wG.items()})
    print({k: round(v, 4) for k, v in LEARNED.items()}, "(macro-F1 de validation HORS-ÉCHANTILLON des combinaisons apprises)")
'''))
c.append(code('''
rows, PRED = [], {}
for nm in CT:
    pr_v, pr_t = CV[nm], CT[nm]; pred = pr_t.argmax(1); s = metrics.scores(yt, pred); lo, hi = metrics.bootstrap_ci(yt, pred, gt, n=100 if QUICK else 200)
    rows.append({"modèle": nm, "val macro-F1": metrics.scores(yv, pr_v.argmax(1))["macro_f1"], "test macro-F1": s["macro_f1"], "IC95 bas": lo, "IC95 haut": hi,
                 "test F1 (priors unif.)": metrics.macro_f1_uniform(yt, pred), "bal-acc": s["bal_acc"], "QWK": s["qwk"], "ECE": metrics.ece(pr_t, yt)}); PRED[nm] = pred
R = pd.DataFrame(rows).sort_values("test macro-F1", ascending=False).reset_index(drop=True); display(R.round(4)); R.to_csv(f"{OUT}/results_final.csv", index=False)
print("Rappel : la colonne « val » des combinaisons apprises est la valeur hors-échantillon (empilement) ou optimiste (gloutonne) ; la décision utilise la version hors-échantillon.")
'''))
c.append(md("## 2. Choix du modèle final (VALIDATION uniquement)"))
c.append(code('''
assert SIMPLE, "aucun modèle profond trouvé (noms commençant par vit/cnxt) : lancez le notebook 06 ou réglez DEEP_PREFIX / PROBS_DIRS"
vf1 = lambda nm: metrics.scores(yv, CV[nm].argmax(1))["macro_f1"]
best_simple = max(SIMPLE, key=vf1); FINAL, why = best_simple, f"meilleur candidat simple sur la validation (macro-F1 val {vf1(best_simple):.4f})"
better = [(v, k) for k, v in LEARNED.items() if v > vf1(best_simple) + MIN_GAIN]
if better:
    v, k = max(better); FINAL, why = k, f"combinaison apprise : macro-F1 val hors-échantillon {v:.4f} > meilleur simple {vf1(best_simple):.4f} + {MIN_GAIN}"
print("MODÈLE FINAL :", FINAL, "|", why)
pv_f, pt_f = CV[FINAL], CT[FINAL]; pred = PRED[FINAL]
singles = [n for n in deep]; best_single = max(singles, key=lambda n: metrics.scores(yv, VAL[n].argmax(1))["macro_f1"]) if singles else None
print("meilleur modèle profond seul (sur la validation) :", best_single)
'''))
c.append(md("## 3. Comparaison statistique (bootstrap apparié par image) et calibration"))
c.append(code('''
refs = [("meilleur modèle profond seul", best_single)] + [(f"référence : {n}", n) for n in ("dino_probe", "stacking") if n in TEST]
for lab, n in refs:
    if n is None or n == FINAL: continue
    for met in ("macro_f1", "macro_f1_uniform"):
        r = metrics.paired_bootstrap(yt, pred, PRED[n], gt, n=100 if QUICK else 300, metric=met)
        print(f"{FINAL}  −  {lab}  [{met:16s}]  Δ = {r['diff']:+.4f}  IC95 % [{r['ci95'][0]:+.4f} ; {r['ci95'][1]:+.4f}]  p = {r['p_value']:.3f}   ->", "différence établie" if r["ci95"][0] > 0 or r["ci95"][1] < 0 else "différence NON établie (IC contient 0)")
T = ensemble.fit_temperature(pv_f, yv); pt_cal = ensemble.apply_temperature(pt_f, T)
tp = np.bincount(y_all[P.index("train", clean=True)], minlength=4) / len(P.index("train", clean=True)); qest, pt_adj = prior.em_prior(pt_cal, tp)
print(f"\\nTempérature (ajustée sur la validation) T = {T:.3f}")
display(pd.DataFrame({"prior train": tp, "prior test RÉEL": np.bincount(yt, minlength=4) / len(yt), "prior test estimé (EM, sans étiquettes)": qest}, index=CLASSES).round(3))
rows = []
for nm, pr in (("brut", pt_f), ("calibré (T)", pt_cal), ("calibré + priors corrigés", pt_adj)):
    s = metrics.scores(yt, pr.argmax(1)); rows.append({"variante": nm, "macro-F1": s["macro_f1"], "macro-F1 (priors unif.)": metrics.macro_f1_uniform(yt, pr.argmax(1)), "bal-acc": s["bal_acc"], "accuracy": s["acc"], "ECE": metrics.ece(pr, yt)})
display(pd.DataFrame(rows).set_index("variante").round(4))
print("La correction de priors est une ANALYSE (elle suppose que le test reflète le déploiement) : elle n'est pas appliquée au modèle final.")
'''))
c.append(md("## 4. Analyse du modèle final : par classe, par catastrophe, confusion"))
c.append(code('''
print("Modèle final :", FINAL); display(metrics.per_class(yt, pred).round(3))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6)); top = R.head(10).iloc[::-1]
ax[0].barh(top["modèle"], top["test macro-F1"], xerr=[top["test macro-F1"] - top["IC95 bas"], top["IC95 haut"] - top["test macro-F1"]]); ax[0].set_title("Macro-F1 test (IC 95 %) — 10 meilleurs")
cm = metrics.conf(yt, pred); ax[1].imshow(cm, cmap="Blues", vmin=0, vmax=1); ax[1].set_xticks(range(4)); ax[1].set_yticks(range(4)); ax[1].set_xticklabels(CLASSES, rotation=30); ax[1].set_yticklabels(CLASSES); ax[1].grid(False)
for i in range(4):
    for j in range(4): ax[1].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black")
ax[1].set_title(f"Confusion — {FINAL}", fontsize=9); plt.tight_layout(); plt.savefig(f"{OUT}/fig/08_final.png"); plt.show()
print("Par catastrophe :"); display(metrics.by_group(yt, pred, disaster[te], min_n=30).round(3))
cmp_ = metrics.by_group(yt, pred, disaster[te], min_n=30).set_index("groupe")[["n", "macro_f1"]].rename(columns={"macro_f1": "modèle final"})
cmp_["catastrophe seule"] = metrics.by_group(yt, PRED["ref_catastrophe_seule"], disaster[te], min_n=30).set_index("groupe")["macro_f1"]
cmp_["gain"] = cmp_["modèle final"] - cmp_["catastrophe seule"]; print("\\nMacro-F1 AU SEIN de chaque catastrophe : modèle final contre « catastrophe seule » (sans pixels)"); display(cmp_.round(3))
'''))
c.append(md("## 5. Analyse d'erreurs : les confusions minor ↔ major"))
c.append(code('''
err = np.where((pred != yt) & (np.abs(pred - yt) == 1))[0]
print(f"{(pred != yt).sum():,} erreurs, dont {len(err):,} entre classes voisines ({len(err)/max((pred != yt).sum(), 1):.0%})")
rng = np.random.default_rng(0); pick = rng.choice(err, min(8, len(err)), replace=False) if len(err) else []
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4)); ax = np.atleast_2d(ax)
for j, i in enumerate(pick):
    r = int(te[i]); ax[0, j].imshow(np.array(P.pre[r])); ax[1, j].imshow(np.array(P.post[r])); ax[0, j].set_title(f"vrai {CLASSES[yt[i]][:5]}\\nprédit {CLASSES[pred[i]][:5]}", fontsize=8)
    ax[0, j].axis("off"); ax[1, j].axis("off")
plt.suptitle("Erreurs entre classes voisines (haut : avant, bas : après)"); plt.tight_layout(); plt.savefig(f"{OUT}/fig/08_erreurs.png"); plt.show()
conf_ = np.where(CT[FINAL].max(1) >= np.quantile(CT[FINAL].max(1), 0.9))[0]; print(f"Erreurs parmi les 10 % de prédictions les plus confiantes : {(pred[conf_] != yt[conf_]).mean():.1%} (vs {(pred != yt).mean():.1%} au total)")
'''))
c.append(md("## 6. Hold officiel (lu UNE seule fois) et export"))
c.append(code('''
ph = CH.get(FINAL); yh = y_all[ho]
if ph is not None and len(ph) == len(ho):
    sh = metrics.scores(yh, ph.argmax(1)); print(f"HOLD officiel ({len(ho):,} bâtiments), modèle final : macro-F1 = {sh['macro_f1']:.4f} | bal-acc {sh['bal_acc']:.4f} | QWK {sh['qwk']:.3f} (test : {metrics.scores(yt, pred)['macro_f1']:.4f})")
else:
    sh = None; print("Probabilités du hold indisponibles pour ce candidat (relancer le notebook 06 avec les mêmes graines, ou joindre PROBS_DIRS).")
fin = R[R["modèle"] == FINAL].iloc[0]
summary = {"final": FINAL, "why": why, "split_md5": experiment.split_fingerprint(P.meta), "temperature": T, "weights_greedy": wG, "families": {f: m for f, m in FAM.items()},
           "test": {k: float(fin[k]) for k in ("test macro-F1", "IC95 bas", "IC95 haut", "test F1 (priors unif.)", "bal-acc", "QWK", "ECE")}, "hold": sh, "env": experiment.env_info()}
json.dump(summary, open(f"{OUT}/final_model.json", "w"), indent=2, ensure_ascii=False, default=float)
print("SYNTHÈSE (calculée à l'exécution)")
print(f"- Modèle final : {FINAL} ({why})")
print(f"- Test : macro-F1 {fin['test macro-F1']:.3f} [{fin['IC95 bas']:.3f} ; {fin['IC95 haut']:.3f}] | priors uniformes {fin['test F1 (priors unif.)']:.3f} | bal-acc {fin['bal-acc']:.3f} | QWK {fin['QWK']:.3f} | ECE {fin['ECE']:.3f}")
'''))
c.append(md("""
## Limites à écrire dans le rapport
* **Toits, pas structures** : une image satellite montre l'extérieur ; des dégâts structurels invisibles ne sont pas détectables.
* **Étiquettes bruitées** : la frontière minor/major est subjective, même après audit (le nettoyage ne porte que sur `train`, jamais sur val/test).
* **Généralisation** : le leave-one-disaster-out (notebook 04) est nettement plus bas que la validation sur catastrophes connues.
* **Priors** : le test est naturel (majorité no-damage) alors que l'entraînement est plafonné par classe ; la correction EM est une estimation, pas une étiquette.
* **Ensembles** : gain modeste et parfois non significatif (IC qui se chevauchent) ; coût de calcul multiplié par le nombre de modèles.
* **Protocoles** : le classifieur est évalué sur des vignettes avec polygones donnés ; le ViT-UNet sur scènes entières (classe par polygone) — les chiffres ne portent pas sur exactement les mêmes bâtiments.
* **Comparabilité** : des chiffres obtenus avec un autre jeu de vignettes ou un autre split (ex. dépôt `xbd_damage`, validation découpée par vignette) ne sont **pas** comparables à ceux-ci.
* **Licence** : xBD est CC BY-NC-SA 4.0 (usage académique, citer Gupta et al. 2019).
"""))
save("notebooks/08_evaluation_finale.ipynb", c)
