# Decisions

- Window: 128 px centred on the building, clamped inside the image, resized to 224 for pretrained encoders.
- Dropped: un-classified buildings and buildings touching the image border (about 3%).
- Training set: equal class sizes spread over events; validation and test keep their natural distribution.
- Protocols A (official split) and B (leave-one-hurricane-out) are frozen before any experiment.
- Black no-data crops: crops with more than 5% black pixels in the before or after crop are dropped (694 of 51,704 train crops, 1.3%).
- Cache: 128 px crops in compressed shards, shared as a Kaggle dataset; training set balanced to 12,926 crops per class.
