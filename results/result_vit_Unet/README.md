# xBD — évaluation des dégâts de bâtiments après catastrophe (Pattern Recognition, M2 I2A, UMBB)

Classification du niveau de dégât (`no-damage`, `minor-damage`, `major-damage`, `destroyed`) de chaque bâtiment à partir de
vignettes **avant / après** catastrophe, sur le jeu de données **xBD** (Gupta et al., 2019).

## Contenu

| Chemin | Rôle |
|---|---|
| `notebooks/01_projet_complet.ipynb` | Baseline classique (couleur/HOG/LBP + SVM), sondes sur ResNet50 et DINO gelés, ensembles (RF + OOB, XGBoost, stacking OOF), CBIR, PCA, analyse d'erreurs |
| `notebooks/02_vit_siamese_ingenieur.ipynb` | ViT siamois fine-tuné (plusieurs graines), perte ordinale, calibration, décalage de prévalence, risque-couverture, attention, U-Net optionnel |
| `notebooks/03_pipeline_final.ipynb` | **Version finale (session longue)** : recherche d'hyperparamètres sur la validation, EMA, ViT-S ×3 graines (+ ViT-B optionnel), TTA à 8 symétries, garde-fou de temps, reprise automatique, diagnostic de fuite val/test, calibration, abstention |
| `notebooks/04_xbd_complet.ipynb` | **Jeu xBD complet** (images originales + polygones) : vignettes extraites, split **par image**, résultats **par catastrophe**, test **leave-one-disaster-out**, ViT-S siamois, confirmation unique sur `hold`, U-Net, évaluation de bout en bout (scores par pixel non officiels) |
| `src/xbd/` | Package réutilisable : `data`, `metrics`, `calibration`, `losses`, `models`, `train`, `pipeline`, `geometry`, `crops`, `generalization`, `frozen`, `explain`, `localization` |
| `tests/` | Tests `pytest` (métriques, calibration, split/fuites, rasterisation, perte ordinale…) |
| `scripts/train_siamese.py` | Entraînement en ligne de commande |
| `app/demo.py` | Démo Streamlit (paire avant/après -> niveau de dégât) |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                       # les tests torch sont ignorés si PyTorch n'est pas installé
```

## Utilisation

Données attendues (cache de vignettes `.npz` avec `pre`, `post`, `y`) : `<cache>/train_bal/*.npz` et `<cache>/test/*.npz`.

```bash
export XBD_CACHE_DIR=/chemin/vers/xbd_cache
export XBD_OUT_DIR=outputs
python scripts/train_siamese.py --cache-dir $XBD_CACHE_DIR --out-dir $XBD_OUT_DIR --seeds 42 1337 2024
streamlit run app/demo.py -- --ckpt outputs/siamese_vit_seed42.pth
```

Sur Kaggle : activer le GPU et Internet (téléchargement de DINO), ajouter ce dépôt comme *dataset* ou le cloner, puis ouvrir le notebook 02.
`QUICK=1` lance un test rapide (1 graine, 2 epochs). `XBD_ORIGINAL_DIR` (dossier avec `images/` et `labels/` xBD) active la section U-Net.

## Protocole d'évaluation

- **Split** train / validation / test figé : validation extraite du train (graine 42, 15 %), test = dossier `test` du cache, utilisé **une seule fois**.
  L'empreinte MD5 du split est enregistrée et comparée entre notebooks. Contrôle de doublons exacts train/test.
- **Métrique principale : macro-F1.** Le test est très déséquilibré (≈ 77 % de `no-damage` d'après la distribution du cache) alors que le train est
  équilibré : l'accuracy est trompeuse, et le macro-F1 de validation n'est pas comparable à celui du test. On rapporte donc aussi le macro-F1 sous priors
  uniformes (`macro_f1_balanced`) et la balanced accuracy.
- **Rigueur statistique :** intervalles de confiance bootstrap, test bootstrap **apparié** entre modèles, plusieurs graines.
- **Sélection de modèle sur la validation uniquement.**

## Limites connues

- Sans identifiant d'image dans le cache, le split de validation est stratifié par vignette (fuite optimiste possible) ; pas de résultats par catastrophe.
- Les modules `train`, `frozen`, `explain`, `app` et l'entraînement U-Net n'ont pas pu être exécutés sur GPU lors de l'écriture : ils sont vérifiés par compilation et
  par tests unitaires sur CPU (`tests/test_torch_modules.py`, à lancer là où PyTorch est installé). **Valider un premier run avec `QUICK=1` avant un entraînement complet.**
- Images satellites = toits seulement : l'outil aide à prioriser, il ne remplace pas l'inspection terrain.
- Étiquettes `minor` / `major` ambiguës (bruit d'annotation).

## Licences et sources

- xBD : CC BY-NC-SA 4.0 (usage non commercial, à confirmer sur https://xview2.org/dataset). Citer : Gupta, R. et al., *xBD: A Dataset for Assessing Building Damage
  from Satellite Imagery*, arXiv:1911.09296, 2019. Les vignettes proviennent d'une copie dérivée (Kaggle) : citer aussi la source originale.
- DINO (Apache 2.0), `segmentation-models-pytorch` (MIT). Les données ne sont jamais versionnées (voir `.gitignore`).

## Session longue (notebook 03)

`QUICK=1` : test de bout en bout sur un sous-échantillon. `BUDGET_HOURS` (défaut 10) : le notebook mesure la vitesse puis réduit son plan s'il dépasse le budget. `XBD_RESUME_DIR` : reprend depuis la sortie d'une session précédente (checkpoints et logits déjà calculés ne sont pas refaits).

## Notebook 04 (xBD complet)

Données : dataset `xbd-dataset` (dossiers `tier1`, `tier3`, `test`, `hold`, chacun avec `images/` et `labels/`). `XBD_ROOT` et `XBD_REPO` se règlent en tête de notebook. `QUICK=1` teste tout le code sur un très petit échantillon ; `N_FIT` fixe le nombre de bâtiments par classe pour l'entraînement ; `BUDGET_HOURS` limite le nombre de graines. Les vignettes sont écrites dans `/kaggle/temp` (non sauvegardé en sortie) et réutilisées si elles existent.
