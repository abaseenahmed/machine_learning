# Feature Engineering

`Data/house_price_prediction.csv` is the source house-price dataset.

Run the feature-creation example from the repository root:

```powershell
python Feature_Engineering/Feature_Creation/featureCreationImplementation.py
```

The script writes `Data/house_price_prediction_featured.csv` and adds:

- Sale year, month, and day of week from the sale date.
- House age at sale, renovation status, and years since renovation. A renovation
  year is treated as valid only when it falls between the build year and sale year.
- Living area per bedroom, bathrooms per bedroom, basement share of living area,
  and lot-to-living-area ratio. Ratios with a zero denominator are set to zero.
- Pairwise interactions among living area, bedrooms, and bathrooms.

The target `price` is preserved but is not used to calculate any engineered
features.
