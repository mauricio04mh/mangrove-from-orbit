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
- `unet.pt` – U-Net weights (PyTorch)
