# Damage Assessment from Satellite Imagery (xBD)

Post-disaster building damage classification from **before/after satellite image pairs**.
Each building is labelled **no damage / minor / major / destroyed** to help prioritise
emergency response.

## Dataset

[xBD](https://xview2.org/dataset) (xView2, CC BY-NC-SA 4.0): 4,665 pre/post pairs,
272,041 labelled buildings, 10 disasters. **The data is not stored in this repository.**

## Approach

1. **Frozen features** — handcrafted (colour / LBP / HOG) and pretrained (DINOv2, ResNet50)
   embeddings, then logistic regression, XGBoost and stacking.
2. **Fine-tuning** — siamese backbones (DINOv2 ViT-S, ConvNeXt-T-FPN) on crops around each
   building, with an ordinal loss and class-balanced sampling.
3. **Full-train retraining & ensembling** — finalists retrained on the full train split, mean
   ensemble, prior correction and OOF-tuned offsets.
4. **Segmentation (no building outlines needed)** — a siamese U-Net (ResNet34 encoder) that
   labels every pixel as background / no damage / minor / major / destroyed.

## Results (test set, official split)

| Model | Macro-F1 |
|---|---|
| Handcrafted features + Random Forest | 0.479 |
| Frozen DINOv2 + stacking | 0.683 |
| Fine-tuned siamese ensemble | 0.788 |
| **Best ensemble (levels 3 + 3b)** | **0.810** |
| Siamese U-Net (building level) | 0.804 |

Under leave-one-hurricane-out the scores drop to ~0.25–0.45: the models transfer poorly to an
unseen disaster. Full analysis in [docs/report.md](docs/report.md).

## Repository layout

```
src/        core library (config, index, splits, crop extraction, features)
scripts/    runnable experiments (caching, baselines, fine-tuning, search, segmentation)
notebooks/  exploration and experiments
tests/      pytest unit tests
docs/       full report, decisions, experiment log
results/    JSON / CSV / PNG results and figures
data/       local only (git-ignored)
```

## Setup

```bash
git clone https://github.com/raouf2103/Damage-Assessment-from-Satellite.git
cd Damage-Assessment-from-Satellite
pip install -r requirements.txt
python -m src.build_index --root /path/to/xbd --out data/index.csv   # one row per building
pytest -q tests
```

## Reference

Gupta, R. et al. *xBD: A Dataset for Assessing Building Damage from Satellite Imagery.*
arXiv:1911.09296, 2019.
