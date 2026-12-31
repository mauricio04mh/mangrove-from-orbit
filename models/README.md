# models/

Fitted models. They are not in git (`.gitignore`): each script writes its own again.

- `rf.joblib` – Random Forest (scikit-learn), written by `scripts/rf_train.py` (`docs/random-forest.md`). A dict:
  - `model`: the fitted `RandomForestClassifier`
  - `features`: names of its inputs, in order (`mangrove.rf.ALL_FEATURES` holds every one;
    `mangrove.rf.block_features` computes them for a block)
  - `threshold`: probability of mangrove from which a pixel is mapped as mangrove, chosen on val
  - `params`, `seed`: hyperparameters and seed, to fit it again
  - `cross_validation`, `val`: scores of the chosen hyperparameters and features, and on val
  - `baselines`: thresholds of the index baselines (MVI, NDVI), chosen on val
  - `sklearn`: version of scikit-learn that fitted it; load it with the same one

  ```python
  import joblib
  bundle = joblib.load("models/rf.joblib")
  ```
  The maps record the first 16 hex digits of its sha256 (`mangrove.rf.model_id`) in their `model` tag.
- `unet.pt` – U-Net (PyTorch), written by `scripts/unet_train.py` (`docs/unet.md`). A dict:
  - `model_state`: `state_dict` of a `segmentation_models_pytorch.Unet("resnet34", in_channels=len(features),
    classes=1)` — the architecture itself is not saved, only its weights, so it must be rebuilt first
    (`scripts/unet_predict.py`'s `load_model()`)
  - `features`: names of its 17 inputs, in order (`mangrove.rf.FEATURES` + elevation + water distance, the same
    the Random Forest's own feature selection chose; `mangrove.rf.block_features` computes them for a block)
  - `mean`, `std`: of each feature over the train blocks, to normalize an input the same way before it goes in
  - `threshold`: probability of mangrove from which a pixel is mapped as mangrove, chosen on val
  - `epoch`, `epochs`: the epoch this checkpoint is from, and how many were run in total
  - `pretrained`: `"imagenet"` if the encoder started from ImageNet weights, `"none"` if trained from scratch
    (no network when it trained)
  - `val`: scores on val at `threshold` (iou, f1, precision, recall, overall)
  - `seed`: to train it again
  - `calibration` (once `scripts/unet_calibrate.py` has run): `{"a", "b", "fitted_on"}` of the Platt scaling
    `p = sigmoid(a z + b)` of the network's logit `z`, fitted on val; `scripts/unet_predict.py` writes band 1 with it.
    Training writes a bundle without it, so calibrate again after training

  ```python
  import torch
  bundle = torch.load("models/unet.pt", map_location="cpu", weights_only=False)
  ```
  The maps record the first 16 hex digits of its sha256 (`scripts/unet_predict.py`'s own `model_id`) in their
  `model` tag, the same way `rf.joblib`'s maps do.
