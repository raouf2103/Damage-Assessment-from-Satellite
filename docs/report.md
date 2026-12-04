# Post-Disaster Building Damage Assessment from Satellite Images (xBD)


We compare satellite images of the same area taken before and after a disaster and classify each
building's damage level (no damage, minor, major, destroyed) to help prioritize emergency response.
In the main pipeline (levels 1 to 6) building outlines are taken as given and we classify a crop around each building
from the before and after images. A separate segmentation module (level 7) removes this assumption: a siamese U-Net
labels every pixel of the full before and after images.

## Team


Roles to distribute: data and splits, classical baseline, representations (DINOv2/ResNet) and linear probing,
ensembles (RF/OOB, XGBoost, stacking), fine-tuning and model search, evaluation and error analysis, retrieval module,
segmentation module (U-Net), demo, report. Everyone must understand the whole pipeline.

## Dataset

xBD (Gupta et al., 2019, https://xview2.org/dataset), licence CC BY-NC-SA 4.0. We use the Kaggle copy of the
challenge subset: 4,665 pre/post pairs, 272,041 labeled buildings, 10 events. The data is **not** stored in this repository.
Cached crops (128 px, before and after) are shared as a private Kaggle dataset.

## Method

**Level 1 (frozen features)**

1. **Classical baseline:** colour, LBP and HOG differences between before and after crops, then LinearSVC or
   Random Forest (OOB error), with an optional building-size feature to measure the size shortcut.
2. **Learned representations:** frozen DINOv2 ViT-S/14 and ResNet50 embeddings of the before crop, the after crop
   and their difference; linear probing (logistic regression).
3. **Ensembles:** XGBoost on PCA-reduced embeddings, and stacking of three base models (logistic regression on
   each encoder, XGBoost) with out-of-fold predictions grouped by image (GroupKFold) and a logistic-regression
   meta-learner.
4. **Prior correction:** probabilities are reweighted by (target prior / training prior). The target prior is the
   class distribution of the official `hold` split, so no test labels are used.
5. **Specialized module:** content-based retrieval of similar damage examples on the embeddings
   (cosine similarity, precision@k and mAP, with a same-event vs other-event analysis).

**Level 2 (end-to-end fine-tuning on the balanced sample, protocol A only)**

6. **Siamese fine-tuning** (`scripts/finetune_siamese.py`): one shared backbone encodes the before and the after
   crop; the head sees `[f_before, f_after, f_after - f_before]`. Loss = cross-entropy (label smoothing 0.1) plus an
   ordinal term (cumulative binary targets y>0, y>1, y>2, since damage levels are ordered); the final probabilities
   average the class head and the ordinal head. Augmentation: the same flip/rotation (8 dihedral transforms) on the
   before and after crop, plus mild independent brightness/contrast jitter. AdamW, cosine schedule with warm-up,
   mixed precision, separate learning rates for backbone and head, 8-way dihedral test-time augmentation.
7. **Model search** (`scripts/autosearch.py`): time-budgeted, resumable, three stages. (1) Screen random configurations
   across 8 model families (ConvNeXt-T/S, DINOv2 ViT-S/B, EfficientNet-B3, ResNet50, and two "FPN" models that add a
   U-Net-style multi-scale before/after change decoder on a CNN backbone) on the full window and on centre-zoomed
   96/64 px views, for 3 epochs on half of fold 0. (2) Refine the best configurations for 8 epochs. (3) Train the best
   distinct model families on the 5 folds (GroupKFold by image), giving out-of-fold (OOF) probabilities.
8. **Final ensemble:** mean of the models' probabilities, then prior correction and per-class logit offsets tuned
   on the OOF predictions only (reweighted to the `hold` class distribution) and applied once to the test set.
   A logistic-regression stack was also tried; the plain mean was chosen on OOF (and was also better on test).

**Level 3 (same models, full training split, protocol A only)**

9. **Retraining on all training buildings** (`scripts/train_full.py`): `train_bal` keeps only about a third of the
   training buildings (every class is capped at the smallest one), so most no-damage crops are never seen and the
   validation folds have an artificial 25/25/25/25 class mix. Level 3 retrains the same two finalists of the search
   (DINOv2 ViT-S `c6dfc61b`, ConvNeXt-T-FPN `c5e44bee`; same configurations and the same number of optimisation
   steps, 5,101 at batch size 64) on the **full official train split**: 152,644 usable crops, cut from the raw xBD
   images with the same 128 px window and the same black-crop filter. Each batch is drawn from the whole fold-training
   pool with class weights proportional to count^-0.5 (square-root balancing). Folds are GroupKFold by image, so
   validation uses the natural class mix. The prior correction uses the class mix the models were effectively trained
   on, offsets are tuned on the OOF rows only (reweighted to the `hold` distribution), and the test set is used once
   at the end, with a paired image-level bootstrap against the level 2 predictions.

**Level 4 (does more training or a bigger ensemble help? protocol A only)**

10. **Plateau checks** (`scripts/train_full_v2.py`, the same script as step 9 with a `--tag` option so that parallel
    experiments write to separate result folders, and `scripts/merge_full.py`). (a) The DINOv2-S finalist was retrained on
    the full train split with twice the optimisation steps (10,202 instead of 5,101; tag `long`). (b) `merge_full.py`
    evaluates every subset of the available members from their saved fold probabilities (CPU only): the best subset
    and the choice between prior correction and OOF-tuned offsets are made on the OOF rows only, the test set is read
    once, and a paired image-level bootstrap compares the result with the level 3 ensemble.

**Level 5 (does fine-tuning transfer to an unseen hurricane? protocol B)**

11. **Protocol B for the fine-tuned model** (`scripts/protocol_b_ft.py`, same protocol as `baseline_loeo.py`): the
    configuration of the DINOv2-S finalist (`c6dfc61b`) is trained on each protocol B training set (3 held-out
    hurricanes x 2 variants = 6 runs, 3,000 class-balanced steps each, one seed) and evaluated on the held-out
    hurricane's `test` crops.

**Level 3b (target-centred crops, protocol A only)**

12. **Crop placement and target marking** (`scripts/train_full_v3.py`, `scripts/crop_modes.py`). The cached crops use a
    128 px window clamped inside the image, so about 21% of the buildings are more than 8 px off the window centre
    (13% more than 32 px) and the model is never told which building carries the label. The OOF macro-F1 of the level 3
    ensemble was lower for those buildings (0.750 for more than 32 px off, against 0.768 for centred ones). Level 3b
    retrains the same two models with `--crop centre` (the window is always centred on the building; the part outside
    the image is filled by replicating the edge pixels, never with black) and `--mark box` (a 1 px magenta outline of the
    building's bounding box drawn on both crops). The test crops are rebuilt from the raw images with the same options
    for the same buildings, so the comparison with level 3 is paired. `merge_full.py` then scores every subset of the
    four level 3 / 3b models on OOF only, picks the best subset and offsets there, and reads the test set once.

**Level 7 (semantic segmentation module, protocol A only)**

13. **Siamese U-Net** (`scripts/unet_xbd_siamese.py`, notebook `notebooks/unet_xbd_siamese.ipynb`). The classifier of
    levels 2 to 6 needs the building outlines; this module does not. It reads the full 1,024 px before and after images
    and labels every pixel as background, no damage, minor, major or destroyed.
    - *Architecture (37.2 M parameters):* a ResNet34 encoder (ImageNet weights) shared by the two dates and run on both
      in one batch. At each of the five scales the two feature maps are fused as `[a, b, b - a, |b - a|]` (3x3 convolution
      plus scSE attention). The decoder is a U-Net with scSE blocks and an extra full-resolution skip from the six raw
      channels, so that small buildings keep their detail. Two heads: a 5-class damage head and a binary building head.
    - *Loss:* class-weighted cross-entropy (weights proportional to pixel frequency^-0.5, background capped) plus Dice on
      the four damage classes plus BCE and Dice on the building head. Pixels of `un-classified` buildings are ignored by
      the damage loss and count as building in the localization target.
    - *Training:* random 512 px crops; with probability 0.7 the crop is centred (with jitter) on a building drawn with
      weight count^-0.75 of its class, so minor, major and destroyed are seen far more often than their pixel share
      (0.12%, 0.32% and 0.02%). The same dihedral transform is applied to both dates and the mask, plus mild independent
      brightness/contrast jitter. AdamW (1e-4 encoder, 1e-3 decoder), warm-up and cosine schedule, mixed precision,
      gradient clipping, EMA weights (decay 0.999), 30 epochs of 400 steps at batch size 6, one seed (42).
    - *Selection and inference:* the checkpoint is chosen on a fixed 150-image subset of `hold` (xView2-style pixel score),
      inference uses 8-fold dihedral test-time augmentation, and the building probability threshold (0.5) is chosen on
      all of `hold`. `test` is read once.
    - *Prior correction:* the probabilities of minor, major and destroyed are multiplied by three factors (no damage fixed
      at 1) tuned on `hold` to maximise the building-level macro-F1, then applied once to `test`. No retraining is needed.
    - *Evaluation:* (a) pixel level: localization F1 (building against background, all pixels) and the xView2 score
      0.3 x localization F1 + 0.7 x harmonic mean of the four damage F1. The damage F1 is computed as in the challenge
      definition, only on pixels inside the ground-truth building footprints with background ignored; a building pixel
      predicted as background counts as a miss. This is our own implementation, not the official scorer. A variant over
      all pixels (background included) was used for checkpoint and threshold selection; (b) building level:
      for every ground-truth footprint not touching the image border, the predicted class probabilities are averaged inside
      the polygon and the arg-max over the four damage classes is taken. (b) is the same task as the crop classifier but
      with different buildings (see level 7 results).

## Protocols (frozen before any experiment)

- **Preparation:** drop `un-classified` buildings and buildings touching the image border; 128 px window centred on
  the building, clamped inside the image; crops with black no-data areas (more than 5% of the pixels) are dropped.
- **Protocol A:** official train/test/hold split. Probably optimistic: all events appear in every split.
  Levels 1 and 2 train on a class-balanced sample (`train_bal`, 51,010 crops after filtering); level 3 trains on the
  full train split (152,644 crops, natural mix with square-root balanced sampling); level 3b uses the same buildings with
  the window centred on each building and its outline drawn (step 12). The test set is the same for all
  levels and keeps its natural distribution (77% no-damage, 14,863 crops).
- **Protocol B:** leave-one-hurricane-out among Matthew, Michael and Harvey. Training uses the crops of the other
  events from both `train_bal` and `test`; evaluation uses the held-out hurricane's `test`-split crops.
  Two variants: train on the other two hurricanes only, or on all other events. Class-balanced weights are used.
  **Fine-tuning was evaluated under protocol B for the DINOv2-S finalist only (level 5, one seed); levels 3, 3b and the ConvNeXt-T-FPN were not.**
- **Level 7 (U-Net):** same official train/hold/test split of the images (2,799 / 933 / 933 pairs), trained on `train`.
  Unlike the classifier it does not use the crop preparation: no black-crop filter and no 128 px window; building-level
  scores use every labeled building of the 933 test images that does not touch the image border (48,558 buildings,
  76.6% no damage), not the 14,863 crops of the classifier test set. `hold` is used for the checkpoint, the threshold and
  the class factors; `test` is read once.
- **Never split by building:** crops of the same image stay on the same side (GroupKFold by image).
- **Metrics:** macro-F1 (over the four classes), per-class F1, confusion matrix, per-event results,
  3 seeds where the model is random, error gallery.

## Results (test set)

### Protocol A (official split, single run unless noted)

| Model | Macro-F1 |
|---|---|
| Majority class | 0.217 |
| LinearSVC, handcrafted features | 0.430 (0.440 with size) |
| Random Forest, handcrafted features (3 seeds) | 0.479 ± 0.001 (0.482 with size) |
| Logistic regression, DINOv2 (frozen) | 0.640 (0.648 prior-corrected) |
| Logistic regression, ResNet50 (frozen) | 0.642 |
| XGBoost, DINOv2 PCA-128 (frozen) | 0.645 |
| Stacking (3 frozen base models), prior-corrected | 0.683 (0.676 raw) |
| Fine-tuned siamese ConvNeXt-T, 128 px, 12 epochs (fold 0 model) | 0.762 (prior-corrected) |
| Fine-tuned siamese ConvNeXt-T, 160 px, 6 epochs (fold 0 model) | 0.769 (prior-corrected) |
| Fine-tuned siamese DINOv2 ViT-S, 126 px, 6 epochs (fold 0 model) | 0.774 (prior-corrected) |
| Fine-tuned DINOv2 ViT-S, 154 px, 8 epochs, 5-fold mean, tuned offsets | 0.786 |
| Fine-tuned DINOv2 ViT-S + ConvNeXt-T-FPN, 5-fold mean, tuned offsets (level 2, `train_bal`) | 0.788 |
| Same two models retrained on the full train split, sqrt sampling, 5-fold mean, tuned offsets (level 3) | 0.806 |
| Same two models with centred windows and the target outlined (level 3b), 5-fold mean, tuned offsets | 0.806 |
| **Best subset on OOF of the four level 3 / 3b models (3 models), tuned offsets** | **0.810** |
| Siamese U-Net segmentation (level 7), building level with ground-truth footprints, prior-corrected; 48,558 test buildings, not the same set as the rows above | 0.804 (0.793 without correction) |

Per-class F1 (no damage, minor, major, destroyed): frozen stacking 0.930, 0.397, 0.620, 0.785; level 2 ensemble
0.955, 0.598, 0.741, 0.860; level 3 ensemble 0.960, 0.657, 0.741, 0.866; **best level 3 / 3b ensemble 0.961, 0.667, 0.743, 0.867**. Confusion matrix of the level 3 ensemble
(rows = true class):

| true \ predicted | no damage | minor | major | destroyed |
|---|---|---|---|---|
| no damage | 10925 | 420 | 40 | 29 |
| minor | 270 | 966 | 73 | 19 |
| major | 98 | 183 | 740 | 49 |
| destroyed | 58 | 42 | 75 | 876 |

Fine-tuning gained about 10 macro-F1 points over the frozen-feature stack (0.683 to 0.788); most of it comes from
the fine-tuning itself. Choices tried afterwards on the balanced sample moved the score by well under one point
each: input resolution (128 to 160 px), a second backbone family in the ensemble (+0.3 over DINOv2-S alone),
per-class offsets (between -0.3 and +0.5 on test, depending on the model set), and a larger search. Using all training
buildings (level 3) added a further 1.7 points; doubling the training steps afterwards added nothing (level 4);
centring and outlining the target (level 3b) added about 0.4 more in the best ensemble, which is not statistically established.

Out-of-fold macro-F1 over the 5 folds (class-balanced `train_bal`): DINOv2-S 0.757, ConvNeXt-T-FPN 0.748; single-fold
scores range from 0.738 to 0.779, so differences below about 1.5 points between single runs are within noise.

### Level 3: full train split against `train_bal` (protocol A, test set)

| Candidate (mean of the 2 models, 5 folds) | OOF macro-F1 (natural mix, reweighted to `hold`) | Test macro-F1 |
|---|---|---|
| raw probabilities | 0.768 | 0.797 |
| prior-corrected | 0.764 | 0.803 |
| **prior + tuned offsets (chosen on OOF)** | **0.775** | **0.806** |

Single models (OOF + prior correction / test + prior correction): DINOv2-S 0.758 / 0.802, ConvNeXt-T-FPN 0.757 / 0.796.
The OOF macro-F1 of the level 2 ensemble was 0.737 on the same kind of reweighting, but over different rows
(balanced sample), so only the test comparison is paired. On the test set, a paired bootstrap that resamples images
(1,000 draws) gives a difference to the level 2 ensemble (0.788) of **+1.7 points, 95% CI [+0.5, +3.1]**. Most of the
gain comes from the minor class (F1 0.598 to 0.657; recall 59% to 73%, with more no-damage buildings predicted as
minor: 346 to 420); major and destroyed barely change. Results are in `results/full/`.

### Level 4: longer training and a third ensemble member (protocol A, full train split)

| Member (5-fold mean) | OOF, prior-corrected | Test, prior-corrected |
|---|---|---|
| DINOv2-S, level 3 (5,101 steps) | 0.758 | 0.802 |
| ConvNeXt-T-FPN, level 3 | 0.757 | 0.796 |
| DINOv2-S, twice the steps (10,202) | 0.754 | 0.798 |

| Ensemble | OOF | Test |
|---|---|---|
| level 3 pair, prior-corrected | 0.764 | 0.803 |
| level 3 pair + 2x-steps DINOv2-S, prior-corrected | 0.764 | 0.803 |
| level 3 pair, prior + tuned offsets (level 3 result) | 0.775 | 0.806 |
| level 3 pair + 2x-steps DINOv2-S, prior + tuned offsets (chosen on OOF) | 0.776 | 0.804 |

Doubling the optimisation steps did not help: the training loss kept falling (to about 0.62) without any OOF gain
(0.754 against 0.758), and on fold 0 the validation score rose by 0.9 points while the test score fell by 0.1. Adding the extra
member changes the ensemble by less than 0.1 point on OOF and 0.2 on test; against the level 3 ensemble the paired
bootstrap gives -0.2 points, 95% CI [-0.6, +0.2] (it covers test-set sampling only). Offsets tuned on the OOF rows raised
the OOF score by about one point each time but changed the test score by between -0.3 and +0.3 points, so they are not a
reliable gain. We therefore treat 0.80-0.81 as the plateau of this recipe; the only later change with a measurable effect is the level 3b crop change below.
Results are in `results/long/`.

### Level 3b: centred window and target outline (protocol A, full train split)

| Member (5-fold mean, prior-corrected) | OOF, level 3 | OOF, level 3b | Test, level 3 | Test, level 3b |
|---|---|---|---|---|
| DINOv2-S | 0.758 | 0.765 | 0.802 | 0.800 |
| ConvNeXt-T-FPN | 0.757 | 0.764 | 0.796 | 0.798 |
| mean of the two, prior + tuned offsets | 0.775 | 0.782 | 0.806 | 0.806 |

On the test set (14,863 crops, identical buildings) the two pair ensembles are indistinguishable: +0.05 points, 95% CI
[-0.6, +0.7]. On the out-of-fold rows the level 3b models are better, and the gain sits where the change acts.
Macro-F1 by distance between the building and the window centre (raw argmax, mean of the two models, 152,430
buildings common to both runs; paired bootstrap over images):

| Building position in its window | Buildings | Level 3 (clamped) | Level 3b (centred + outlined) | Difference (95% CI) |
|---|---|---|---|---|
| centred (up to 8 px off) | 119,964 | 0.768 | 0.771 | +0.3 [-0.1, +0.7] |
| 8-32 px off | 13,002 | 0.764 | 0.773 | +0.9 [+0.1, +1.8] |
| more than 32 px off | 19,464 | 0.750 | 0.778 | **+2.8 [+2.0, +3.7]** |
| all | 152,430 | 0.765 | 0.772 | +0.7 [+0.3, +1.0] |

The weakness of off-centre buildings is therefore removed (they are now not worse than centred ones), and the overall
effect is small because only 13% of the buildings are far from the centre.

The two crop styles make different mistakes, so mixing them helps a little. Subsets of the four members were scored on
OOF only; the best is the ConvNeXt-T-FPN of level 3 with both level 3b models (OOF 0.773 with prior correction,
0.784 with OOF-tuned offsets), which gives **0.810 on the test set** (per-class F1 0.961, 0.667, 0.743, 0.867). Against
the level 3 ensemble (0.806) this is +0.4 points, 95% CI [-0.1, +0.9], P(better) 0.94, so it is a likely but unproven
gain (the interval covers test-set sampling only). The ensemble of all four members, prior-corrected, gives 0.808 on
test (OOF 0.7725), practically the same. Confusion matrix of the chosen ensemble (rows = true class):

| true \ predicted | no damage | minor | major | destroyed |
|---|---|---|---|---|
| no damage | 10956 | 382 | 37 | 39 |
| minor | 271 | 958 | 78 | 21 |
| major | 101 | 171 | 740 | 58 |
| destroyed | 58 | 33 | 66 | 894 |

Results are in `results/full_cb/`.

### Model search (fold 0, class-balanced validation, macro-F1)

16 of the 24 planned screening configurations ran in the time budget (3 epochs, half of the fold-0 training set);
the 3 best were refined for 8 epochs on the full fold-0 training set.

| Model family | Screening (3 epochs, half data) | Refined (8 epochs) | Time per refined run |
|---|---|---|---|
| DINOv2 ViT-B, 154 px | 0.774 | 0.781 | 74 min |
| DINOv2 ViT-S, 154 px | 0.762 | 0.779 | 26 min |
| ConvNeXt-T-FPN, 160 px | 0.771 | 0.762 | 40 min |

The other screened configurations (ConvNeXt-T/S, EfficientNet-B3, ResNet50, ResNet50-FPN) scored between 0.735 and
0.761. The three configurations promoted to refinement all used the full 128 px window; no centre-zoomed view reached
the top of the screening ranking. Longer training helped the ViT (+1.7 points) but not the ConvNeXt-FPN, which
overfits. DINOv2-B was not used in the final ensemble because its five folds did not fit in the time budget. Per-run
JSON files are in `results/search/runs/`, probabilities in `results/search/probs/`.

### Protocol B (unseen hurricane), macro-F1

| Training data | Model | Matthew | Michael | Harvey | Mean |
|---|---|---|---|---|---|
| 2 hurricanes | RF handcrafted (3 seeds) | 0.192 | 0.219 | 0.084 | 0.165 |
| 2 hurricanes | LinearSVC handcrafted | 0.237 | 0.251 | 0.184 | 0.224 |
| 2 hurricanes | LR DINOv2 | 0.288 | 0.264 | 0.191 | 0.248 |
| 2 hurricanes | XGBoost DINOv2 (3 seeds) | 0.334 | 0.243 | 0.187 | 0.255 |
| 2 hurricanes | Fine-tuned siamese DINOv2-S (1 seed, 3,000 steps) | 0.392 | 0.271 | 0.226 | 0.297 |
| all other events | RF handcrafted (3 seeds) | 0.186 | 0.301 | 0.223 | 0.237 |
| all other events | LinearSVC handcrafted | 0.185 | 0.299 | 0.248 | 0.244 |
| all other events | LR DINOv2 | 0.264 | 0.284 | 0.259 | 0.269 |
| all other events | Fine-tuned siamese DINOv2-S (1 seed, 3,000 steps) | 0.300 | 0.387 | 0.236 | 0.308 |

Controls with LR on DINOv2 (two hurricanes): per-event feature standardization gives 0.301 / 0.254 / 0.240
(mean 0.265); an in-event oracle (train and test inside the same hurricane, GroupKFold by image) gives
0.534 for Matthew, 0.357 for Michael and 0.504 for Harvey.

Fine-tuned model (DINOv2-S, `results/protocol_b_ft/`): the macro-F1 of a classifier that always predicts the most frequent
class of the held-out hurricane is 0.183 (Matthew), 0.199 (Michael) and 0.176 (Harvey). Per-class F1 (no damage, minor,
major, destroyed) when training on the two other hurricanes: Matthew 0.117, 0.659, 0.093, 0.702; Michael 0.534, 0.288,
0.128, 0.135; Harvey 0.654, 0.136, 0.003, 0.112. When training on all other events: Matthew 0.340, 0.221, 0.038, 0.602;
Michael 0.733, 0.247, 0.253, 0.317; Harvey 0.709, 0.000, 0.009, 0.225. In the all-events Harvey run almost every building is
predicted as no damage (631 of 651 major buildings), so the score is mostly the no-damage class.

### Level 6: adaptation to an unseen hurricane (protocol B, fine-tuned DINOv2-S)

Same model, data and base training as level 5 (`scripts/protocol_b_adapt.py`, results in `results/protocol_b_adapt/`);
one base seed, 3,000 steps. The base scores reproduce the level 5 table exactly. Three kinds of adaptation were tested
on top of each base model, macro-F1 on the held-out hurricane:

- `em`: label-free prior correction. The class prior of the held-out hurricane is estimated from the model's own
  predictions (EM, Saerens et al. 2002) and the posteriors are reweighted. The setting (damp 1) was fixed before the runs;
  damp 0.5 is a sensitivity check.
- `adabn`: BatchNorm statistics recomputed on the unlabeled target crops. DINOv2-S has no BatchNorm layers, so this was
  skipped. It is untested (it needs `--id c5e44bee`, the ConvNeXt-T-FPN).
- `ft_n<N>`: 200 extra fine-tuning steps on N labeled crops of the held-out hurricane mixed with source crops (25% target
  per batch; 2 random draws per N, mean shown). `ft_n0` is the control: the same 200 steps on source crops only.

| Training data | Method | Matthew | Michael | Harvey | Mean |
|---|---|---|---|---|---|
| 2 hurricanes | base (level 5) | 0.392 | 0.271 | 0.226 | 0.297 |
| 2 hurricanes | EM prior correction | 0.370 | 0.208 | 0.176 | 0.252 |
| 2 hurricanes | control, 200 steps, no target labels | 0.387 | 0.280 | 0.238 | 0.302 |
| 2 hurricanes | + 50 labeled crops | 0.461 | 0.256 | 0.326 | 0.348 |
| 2 hurricanes | + 200 labeled crops | 0.459 | 0.278 | 0.381 | 0.372 |
| 2 hurricanes | + 800 labeled crops | 0.463 | 0.282 | 0.410 | 0.385 |
| all other events | base (level 5) | 0.300 | 0.387 | 0.236 | 0.308 |
| all other events | EM prior correction | 0.244 | 0.199 | 0.176 | 0.206 |
| all other events | control, 200 steps, no target labels | 0.299 | 0.378 | 0.234 | 0.304 |
| all other events | + 50 labeled crops | 0.523 | 0.360 | 0.447 | 0.443 |
| all other events | + 200 labeled crops | 0.519 | 0.347 | 0.473 | 0.446 |
| all other events | + 800 labeled crops | 0.527 | 0.340 | 0.484 | 0.450 |

- EM prior correction lowered the score in all six runs (mean 0.297 to 0.252 and 0.308 to 0.206; damp 0.5 gives 0.253
  and 0.238). The estimated priors collapsed onto one or two classes: for Harvey it put 99.7% on no damage (true share
  55%, with 31% major), and for Michael trained on all events 99.2% (true 66%). The mean L1 error of the estimated prior
  is 0.69 and 0.96 (maximum 2). The method assumes the posteriors stay reliable on the new event and only the class mix
  changes; here the model is confidently wrong, so the estimate reinforces its own bias. This is a negative result.
- The control stays within 0.012 of the base score in all six runs, so the extra steps alone explain none of the gain.
- With target labels, training on all other events, 50 labeled crops raise Matthew from 0.300 to 0.523 and Harvey from
  0.236 to 0.447 (mean 0.308 to 0.443); 200 and 800 add little (mean 0.446 and 0.450). These values are close to the
  in-event oracle of the frozen LR probe (0.534 and 0.504), which is a different and weaker model, so the comparison is
  only indicative.
- The gain is not uniform. Michael gets worse as labels are added when training on all events (0.378 control, then 0.360,
  0.347 and 0.340) and stays flat with two-hurricane training. A possible cause, not tested: Michael's test set is 66%
  no damage while the labeled pool is class-balanced, so fine-tuning may push predictions toward the damage classes.
  With two-hurricane training, Matthew gains about 0.07 regardless of N, and only Harvey keeps improving with N
  (0.238, 0.326, 0.381, 0.410).

Caveats: the labeled crops come from the held-out hurricane's `train_bal` images (class-balanced, different images from
the test crops), which is easier than labeling random buildings after a real disaster. There is one base seed, 2 draws
per N, and small test sets (47 destroyed crops for Michael), so only the large effects (Matthew and Harvey with all-event
training) should be trusted. The fine-tuning settings (200 steps, learning rate x0.2, 25% target share) were not tuned.

### Level 7: siamese U-Net segmentation (protocol A, test set)

Training took 107 minutes (30 epochs, one Kaggle GPU); the hold subset score rose until about epoch 25 and then
plateaued (epoch 30: xView2-style 0.682, building macro-F1 0.755 on the 150 monitoring images). On all of `hold` with
TTA the all-pixel xView2-style score by threshold was 0.721 (0.3), 0.724 (0.4), 0.725 (0.5), 0.723 (0.6), so 0.5 was kept.

| Test (933 images, 8-fold TTA) | Before correction | After prior correction |
|---|---|---|
| Building level (48,558 buildings): macro-F1 | 0.7927 | **0.8041** |
| Building level: accuracy | 0.8986 | 0.9063 |
| Building F1 per class (no damage, minor, major, destroyed) | 0.955, 0.651, 0.745, 0.820 | 0.959, 0.664, 0.750, 0.843 |
| Pixel level: localization F1 | 0.862 | 0.862 |
| All-pixel variant: damage F1 (harmonic mean of 4 classes) | 0.656 | 0.661 |
| All-pixel variant: xView2-style score | 0.718 | 0.721 |
| All-pixel variant: F1 per class (background, no damage, minor, major, destroyed) | 0.991, 0.825, 0.482, 0.678, 0.747 | 0.991, 0.827, 0.488, 0.680, 0.755 |
| **Official-style (damage F1 on ground-truth building pixels only): F1 per class (no damage, minor, major, destroyed)** | not computed | 0.885, 0.534, 0.718, 0.812 |
| **Official-style: damage F1 (harmonic mean) / localization F1 / score** | not computed | 0.711 / 0.862 / **0.756** |

The official-style rows follow the xView2 definition (damage F1 only on ground-truth building pixels) and are the ones to
use when comparing with published segmentation results; the all-pixel variant also charges every false building pixel in
the background to the damage classes, so it is lower by construction. Per-class F1 is lower here than at building level
(no damage 0.885 against 0.959) because building pixels predicted as background count as misses, so localization errors
at boundaries and for small buildings reduce every class, and the localization F1 of 0.862 limits the damage scores.
Published xView2 solutions score around 0.8 on this definition, but they train on many more images and use ensembles, and the
test set differs (our own test split of the Kaggle copy), so the numbers show the order of magnitude, not a ranking.

Confusion matrix before correction (rows = true class, building level):

| true \ predicted | no damage | minor | major | destroyed |
|---|---|---|---|---|
| no damage | 34771 | 1825 | 168 | 429 |
| minor | 549 | 3237 | 404 | 196 |
| major | 204 | 417 | 2536 | 338 |
| destroyed | 110 | 78 | 206 | 3090 |

*What the correction does.* Before it, the three damage classes are over-predicted: precision is below recall for
minor (0.583 against 0.738), major (0.765 against 0.726) and destroyed (0.762 against 0.887), while no damage has
precision 0.976 and recall 0.935. Class weights and focus sampling make the training distribution much more balanced than
the real one (77% no damage), so the probabilities are shifted towards the damaged classes. After the correction:
no damage 0.971 / 0.947, minor 0.610 / 0.728, major 0.754 / 0.746, destroyed 0.830 / 0.857 (precision / recall). The gain
is mostly on destroyed (precision +6.8 points, recall -3.0). Minor barely changes: 14% of the minor buildings are still
predicted as no damage and 4% of the no-damage buildings as minor, so the weakness of this class is mainly visual
ambiguity and label noise, not scarcity. The factors were tuned on `hold` only. Accuracy is equal or higher in all ten
events, which supports a small but consistent gain; no bootstrap was run.

| Event (test) | Buildings | Accuracy before | Accuracy after |
|---|---|---|---|
| guatemala-volcano | 27 | 0.889 | 0.926 |
| hurricane-florence | 1,930 | 0.951 | 0.956 |
| hurricane-harvey | 6,722 | 0.822 | 0.832 |
| hurricane-matthew | 3,713 | 0.699 | 0.712 |
| hurricane-michael | 4,924 | 0.671 | 0.703 |
| mexico-earthquake | 10,112 | 0.989 | 0.989 |
| midwest-flooding | 2,126 | 0.961 | 0.961 |
| palu-tsunami | 11,642 | 0.962 | 0.966 |
| santa-rosa-wildfire | 3,798 | 0.984 | 0.985 |
| socal-fire | 3,564 | 0.946 | 0.955 |

Accuracy is shown instead of macro-F1 per event because, in events dominated by one class (for example 98.9% accuracy in
mexico-earthquake), the macro-F1 over four classes is driven by classes with a handful of buildings. The hurricanes
with graded wind damage (Michael, Matthew, Harvey) are the hard ones, as for the crop classifier.

*Comparison with the crop classifier.* The building-level macro-F1 (0.804, or 0.793 without the correction) is close to
the 0.806 to 0.810 of levels 3 and 3b, and the network also finds the buildings (pixel localization F1 0.862). The two
numbers are **not paired**: the U-Net is scored on all 48,558 non-border buildings of the test images using the
ground-truth footprints (so the score measures damage recognition, not localization), while the classifier is scored on
14,863 filtered crops. They should be read as comparable, not equal. Results are in `results/unet/`.

*Negative result: per-building voting.* Giving every connected predicted-building region the class with the highest
mean probability (instead of a per-pixel arg-max) was tested on `hold` only, with the same predictions scored both ways:
official-style score 0.7630 (arg-max) against 0.7634 (voting), minor F1 0.571 against 0.577, destroyed 0.801 against 0.790.
The difference is within noise, so it was not kept and `test` was not read for it. The errors are therefore whole-building
confusions and localization misses, not noisy pixels inside a building.

### Retrieval (DINOv2 frozen, before + after + difference)

Queries come from `test` (1,000 per class), the database is `train_bal`; a neighbour is relevant when it has the
query's damage class. Random reference: 0.25.

| Setting | P@10 | Chance |
|---|---|---|
| All events | 0.647 (P@1 0.654, mAP 0.347) | 0.25 |
| Same event only | 0.659 | 0.465 |
| Other events only | 0.291 | 0.217 |

93.5% of the top-10 neighbours come from the same event as the query (chance: 15.1%).
Across events, minor (0.127) and major (0.162) fall below chance.

## Main findings

- Pretrained embeddings and stacking beat handcrafted features by a wide margin under the official split
  (0.683 against 0.479 macro-F1), and end-to-end fine-tuning of a siamese backbone adds about 10 more points
  (0.788). Training the same two models on all training buildings with square-root class sampling adds 1.7 more
  (0.806). Centring the window on the building and outlining it (level 3b) removes the weakness on off-centre
  buildings, and the best ensemble of the level 3 and 3b models reaches 0.810. The remaining weakness is the minor
  class (F1 0.67): about a fifth of minor buildings are still predicted as no damage.
- Under protocol A, once the model is fine-tuned, the choice of backbone, input resolution and ensembling matters
  little (each moves the score by under one point), and fold-to-fold variation (about ±1.5 points) is larger than
  most of these differences. Using more and more representative training data was the only later change with a
  difference clearly above that noise; twice the training steps and a third ensemble member (level 4) changed nothing
  measurable, so about 0.81 is the plateau of this recipe.
- The classifier does not need the building outlines to be competitive: a siamese U-Net that segments the full images
  reaches 0.804 building-level macro-F1 with ground-truth footprints (0.793 before a post-hoc prior correction), 0.862
  pixel localization F1 and an xView2-style pixel score of 0.756 (level 7). The correction fixes the over-prediction of the damage classes that class weighting
  and focus sampling create (mostly destroyed); minor remains the weakest class (F1 0.664) for the same reason as in the
  crop classifier, visual ambiguity.
- The frozen-feature gain mostly does not carry over to an unseen hurricane. In protocol B all frozen models score
  between roughly 0.08 and 0.33 macro-F1, close to the 0.18 to 0.20 that a classifier predicting only the most frequent
  class of the held-out set would get (computed by hand from the class counts). Fine-tuning changes this only
  slightly: the fine-tuned DINOv2-S scores 0.23 to 0.39 (mean 0.30 and 0.31 for the two variants), about 0.04 to 0.05
  above the frozen LR probe on average. With one seed and scores that move by about 0.1 between variants of the same
  hurricane (Matthew 0.392 to 0.300, Michael 0.271 to 0.387 when more events are added), this difference is not established.
  The 0.81 of protocol A should therefore not be read as the expected score on a new disaster.
- Minor and major damage do not transfer across events (F1 of about 0.01 to 0.15), and retrieval across events is
  below chance for these two classes.
- Embeddings are dominated by scene and event appearance: retrieval mostly returns crops from the same disaster.
- Label-free prior correction does not fix the unseen-hurricane score: it lowers macro-F1 in every run because the
  estimated class mix collapses (level 6). A few labeled crops of the new event do help (mean 0.308 to 0.443 with 50
  crops when training on all other events, against 0.304 for the no-label control), mainly for Matthew and Harvey; the
  effect is absent or negative for Michael, and little is gained beyond 50 crops.
- The loss under event shift differs by hurricane: training inside the same hurricane gives 0.534 (Matthew) and
  0.504 (Harvey) against 0.288 and 0.191 on an unseen event, so these classes are learnable but event-specific;
  Michael is hard even in-event (0.357).
- Adding more training events helps handcrafted features much more (+0.07 mean for the RF) than the embeddings (+0.02).
- The generalized damage scale means different things in different disasters, so classes are not directly
  comparable across events.

## Limitations

- Protocol A scores are probably optimistic (adjacent images of the same event may sit on both sides).
- The level 2 to 3b numbers are protocol A. The fine-tuned DINOv2-S was evaluated under protocol B (level 5) with one
  seed and 3,000 steps per run, and reaches only 0.30 to 0.31 mean macro-F1, so the protocol A numbers are not evidence of
  cross-event generalization. Levels 3 and 3b and the ConvNeXt-T-FPN were not evaluated under protocol B. The level 6 adaptation
  results (one base seed, 2 label draws per N, class-balanced labeled pool, untuned fine-tuning settings) are not
  established for Michael, and AdaBN has not been tested.
- The protocol B test sets are small (1,128, 1,547 and 2,128 crops, with as few as 47 crops in a class), so the
  per-hurricane scores are noisy.
- The test split was used to monitor results during development (it never entered training, offset tuning or
  model selection, which use out-of-fold predictions only), but some design choices (resolution, backbone, the
  decision to retrain on the full split) were made while earlier test scores were visible. A final evaluation on the
  untouched `hold` split is planned.
- Level 2 to 3b results come from one seed per fold model; the seed-to-seed variation was not measured. The bootstrap interval of level 3 covers test-set sampling
  only, not training randomness. Level 3 changed two things at once (all training data and square-root sampling), so
  their effects are not separated. Protocol B and stacking numbers from level 1 are also mostly single runs, and only
  the RF and XGBoost folds use 3 seeds.
- The final ensemble (3 of the 4 level 3 / 3b models) and its offsets were chosen on OOF among 15 subsets; its gain
  over the level 3 ensemble (+0.4 points on test, 95% CI [-0.1, +0.9]) is not statistically established.
- Test macro-F1 is consistently about three points higher than the OOF estimate (0.806 against 0.775 at level 3, 0.810
  against 0.784 for the final ensemble); the
  gap is a property of the split, and the test number should be quoted with that in mind.
- Hyperparameters of the level 1 stack meta-learner, XGBoost and the ResNet50 probe were not tuned. The level 2 search
  covered only part of its plan (16 of 24 screening configurations, 3 refined, 2 models in the final ensemble).
- Model weights of the fine-tuned models are not stored in the repository (only predicted probabilities), so
  Grad-CAM or retrieval with fine-tuned features requires retraining. The U-Net checkpoint (`best_ema.pt`, 149 MB) is
  also kept out of git (over GitHub's 100 MB limit).
- Satellite roofs only: no structural damage inside the buildings, so this does not replace field inspection.
- About 2-3% of xBD labels are noisy, and minor versus major is genuinely ambiguous.
- Level 7 (U-Net): one seed and the official split (probably optimistic, as for protocol A); not evaluated under
  protocol B. Its building-level number uses the ground-truth footprints, drops buildings touching the border and does
  not apply the black-crop filter, so it is not paired with the classifier results. The pixel score follows the xView2
  definition but is our own implementation, computed on our test split of the Kaggle copy and not on the xView2 test set,
  so it is not a leaderboard result. `hold` was used for the checkpoint, the threshold and the class factors;
  the gain of the prior correction (+1.1 macro-F1 points) has no confidence interval.
- Building outlines are assumed given in levels 1 to 6 (and in the building-level evaluation of level 7). The Kaggle
  copy is a third-party upload of the challenge subset.

## Repository layout

```
src/            config, index builder, splits (protocols + balancing), crop extraction, features
notebooks/      exploration and experiments (one notebook per topic, name it by owner)
scripts/        command-line scripts (crop caching, baselines, embeddings, fine-tuning, model search, full-train retraining, crop variants, ensemble merge, protocol B for the fine-tuned model, siamese U-Net segmentation)
tests/          unit tests (pytest)
docs/           experiments_log.md, decisions
results/        JSON results and figures (baseline, stacking, retrieval gallery, confusion matrices)
  finetune/       fold-0 fine-tuning runs and the first two-model ensemble
  search/         model search: runs/ (one JSON per run), probs/ (OOF and test probabilities), final_results.json
  full/           level 3 (full train split): runs/, probs/, full_results.json, full_test_pred.npy
  long/           level 4 (2x training steps, DINOv2-S): runs/, probs/, full_results.json
  full_cb/        level 3b (centred window + outlined target): runs/, probs/, full_train_meta.csv, full_results.json
  protocol_b_ft/  level 5 (protocol B, fine-tuned DINOv2-S): one result per held-out hurricane and variant
  protocol_b_prior_em/  level 6: EM prior correction of the saved level 5 probabilities (prior_em.json)
  protocol_b_adapt/     level 6: EM, AdaBN and few-label fine-tuning: runs/, probs/, protocol_b_adapt.json
  unet/           level 7 (segmentation): unet_results.json, calibration_results.json, train_log.json, curves.png, confusion matrices, qualitative_1.png
reports/        figures and the final report
data/           local only (git-ignored)
```

## Setup and reproduction

```bash
git clone https://github.com/D3EX/xbd-damage-assessment.git && cd xbd-damage-assessment
pip install -r requirements.txt
python -m src.build_index --root /kaggle/input --out data/index.csv   # one row per building
pytest -q tests
```

Run from the repository root (Kaggle paths shown; adapt them locally):

```bash
# 1. crop caches
python scripts/cache_crops.py --set train_bal --out cache
python scripts/cache_crops.py --set test --out cache

# 2. classical baseline, protocol A (3 seeds; add --with-size for the size feature)
python scripts/baseline_classical.py --cache cache --seeds 0 1 2

# 3. classical baseline, protocol B (add --train-on all for all other events)
python scripts/baseline_loeo.py --cache cache --seeds 0 1 2

# 4. embeddings (GPU; needs internet for the pretrained weights)
python scripts/extract_embeddings.py --cache cache --out emb --arch dinov2_vits14
python scripts/extract_embeddings.py --cache cache --out emb --arch resnet50

# 5. fine-tuning, one fold of a 5-fold GroupKFold by image (GPU, about 15-30 min per fold)
python scripts/finetune_siamese.py --cache cache --out ft_dino \
    --arch vit_small_patch14_dinov2.lvd142m --size 126 --lr-bb 3e-5 --epochs 6 --folds 5 --run-folds 0

# 6. model search + 5-fold finalists + final ensemble (GPU, about 6 h with --hours 8.5; resumable)
python scripts/autosearch.py --stage all --hours 8.5 --n1 24 \
    --cache tight=cache --views z96=tight:96 z64=tight:64 --out search

# 7. level 3: retrain the two finalists on the full train split (GPU, about 5.5 h; needs the raw xBD images
#    referenced by data/index.csv; resumable; ids are the configurations selected by step 6)
python scripts/train_full.py --index data/index.csv --cache cache --search results/search \
    --ids c6dfc61b c5e44bee --out full --hours 7 --old-pred results/search/final_test_pred.npy

# 8. level 4: same recipe with a separate result folder (--tag) and twice the steps (about 4.6 h)
python scripts/train_full_v2.py --index data/index.csv --cache cache --search results/search \
    --ids c6dfc61b --tag long --steps 10202 --out long --hours 5.5 --old-pred results/full/full_test_pred.npy

# 9. ensemble of saved members, CPU only (members are tag:id; needs results/<tag>/probs and full_train_meta.csv)
python scripts/merge_full.py --results results --members full:c6dfc61b full:c5e44bee long:c6dfc61b \
    --train-meta results/full/full_train_meta.csv --test-meta cache/test/meta.csv \
    --old-pred results/full/full_test_pred.npy

# 10. level 5: protocol B for the fine-tuned DINOv2-S finalist (GPU, about 1.5 h; resumable)
python scripts/protocol_b_ft.py --cache cache --search results/search --id c6dfc61b \
    --out pb --tag protocol_b_ft --steps 3000 --hours 3.0 --repo .

# 11. level 3b: centred window + outlined target, same two models (GPU, about 6 h; the test crops are rebuilt
#     from the raw images with the same options)
python scripts/train_full_v3.py --index data/index.csv --cache cache --search results/search \
    --ids c6dfc61b c5e44bee --crop centre --mark box --tag full_cb --out full_cb --hours 11 \
    --old-pred results/full/full_test_pred.npy

# 12. final ensemble of the level 3 and 3b members, CPU only (members trained on slightly different row sets
#     are aligned on the building ids with --member-meta)
python scripts/merge_full.py --results results \
    --members full:c6dfc61b full:c5e44bee full_cb:c6dfc61b full_cb:c5e44bee \
    --train-meta results/full/full_train_meta.csv --member-meta full_cb=results/full_cb/full_train_meta.csv \
    --test-meta cache/test/meta.csv --old-pred results/full/full_test_pred.npy

# 13. level 6: EM prior correction of the saved level 5 probabilities (CPU, seconds)
python scripts/protocol_b_prior_em.py --probs results/protocol_b_ft/probs --out results/protocol_b_prior_em

# 14. level 6: EM, AdaBN and few-label fine-tuning on top of fresh base models (GPU, about 20 min per variant and
#     hurricane, about 2 h in total; resumable). For AdaBN use --id c5e44bee (the DINOv2-S has no BatchNorm layers).
python scripts/protocol_b_adapt.py --cache cache --search results/search --id c6dfc61b \
    --out pba --tag protocol_b_adapt --hours 4.0 --repo .

# 15. level 7: siamese U-Net segmentation, training + final evaluation + prior correction
#     (GPU, about 107 min of training and 12 min per evaluation pass with TTA; needs the raw xBD images;
#     --debug is a tiny smoke test, --skip-train reuses best_ema.pt and train_log.json from --out)
python scripts/unet_xbd_siamese.py --root /kaggle/input --out unet
```

The linear probe, XGBoost, stacking, retrieval and the embedding-based protocol B experiments currently run as
Kaggle notebook cells on the files written by step 4. They still need to be exported to `scripts/`.

## Team workflow

- One branch per task (`git checkout -b feature/<topic>`), merge into `main` through a pull request reviewed by one teammate.
- Commit often with clear messages; every member commits their own work (the history is graded).
- Run `git pull --rebase origin main` before pushing; never force-push to `main`.
- Record each experiment in `docs/experiments_log.md` (seed, protocol, features, model, scores).
- Do not commit data, crops, embeddings or model weights; share them as a Kaggle dataset.

## References

Gupta, R. et al. xBD: A Dataset for Assessing Building Damage from Satellite Imagery. arXiv:1911.09296, 2019.