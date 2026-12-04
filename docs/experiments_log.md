# Experiments log

Fill one row per run. Never edit old rows; add a new one.

| Date | Who | Protocol | Features / model | Balancing | Seed | Macro-F1 | Notes |
|---|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |  |

## U-Net siamese (segmentation module), 2026-12-04
- Model: shared ResNet34 encoder, change fusion [a,b,b-a,|b-a|] + scSE, full-res skip, damage + building heads
- Training: 30 x 400 steps, batch 6, crop 512, AdamW, EMA 0.999, seed 42, focus sampling 0.7; 107 min on Kaggle GPU
- Split: official train / hold (checkpoint + threshold) / test (read once), 8-fold TTA
- Test, building level (GT footprints, 48,558 buildings): macro-F1 0.7927, accuracy 0.8986
- After post-hoc prior correction (3 class factors tuned on hold): macro-F1 0.8041, accuracy 0.9063
- Per-class F1 after: no-damage 0.959, minor 0.664, major 0.750, destroyed 0.843
- Pixel level (approximate xView2 score): localization F1 0.862, damage F1 (harmonic) 0.661, score 0.721
- Weak spots: minor vs no-damage ambiguity; hurricane-michael / matthew accuracy about 0.70-0.71
- Limits: one seed; official split has all events in every split (optimistic); no black-crop filter
