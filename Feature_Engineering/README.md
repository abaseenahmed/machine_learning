# Feature Engineering

`Data/house_price_prediction.csv` is the source house-price dataset.

Run the complete house-price feature-engineering pipeline from the repository
root:

```powershell
python Feature_Engineering/Feature_Creation/featureCreationImplementation.py
```

The script reads `Data/house_price_prediction.csv` and writes:

- `Data/house_price_prediction_ml_ready.csv`: the target, engineered features,
  categorical encodings, numeric scaling variants, and feature-selected
  representations.
- `Data/house_price_prediction_feature_selection.csv`: the feature names
  selected by each selection method.

The output includes:

- **Creation and domain features:** sale month/day and cyclical encodings,
  house age, valid renovation status and age, finished area, basement presence,
  area-per-bedroom and area ratios, pairwise room interactions, and degree-2
  polynomial terms for living area, lot area, and house age. Zero-denominator
  ratios are set to zero.
- **Categorical features:** one-hot encoding for city, ZIP/state, and country.
  The high-cardinality street field is ordinal/label encoded instead of
  expanding into thousands of mostly unique indicator columns.
- **Scaling variants:** standard, min-max, robust, and row-wise L2-normalized
  columns. Encoders and scalers are fitted on a reproducible 80% training split
  and applied to all rows; categories not present in the training split are
  handled as unknown values.
- **Selection variants:** filter (`SelectKBest`), wrapper (RFE with Ridge),
  embedded (Random Forest), L1 (Lasso), and L2 (Ridge coefficient ranking).
  Each selected feature group appears in the main CSV with a
  `selected_<method>__` prefix; the L2 selector ranks coefficients because L2
  regularization shrinks coefficients but does not produce exact zeros.

`price` is preserved as the regression target and is never used to calculate
features. The selection methods use only the deterministic 80% training split.
For unbiased model evaluation, perform model validation and any final
preprocessor/selector fitting inside the training folds; do not train on all
duplicated scaling/selection variants at once. In particular, label-encoded
street IDs represent categories, not an ordered numeric scale.
