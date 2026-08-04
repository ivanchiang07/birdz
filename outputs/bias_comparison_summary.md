# Bias Comparison: Naive Random Background vs. Target-Group Background

- Predicted-surface correlation (A vs. B): 0.434
- Mean absolute difference in predicted suitability: 0.493
- Grid points compared: 53540

## Feature importance comparison

| feature                  |   importance_model_a_naive |   importance_model_b_targetgroup |
|:-------------------------|---------------------------:|---------------------------------:|
| seasonal_tmax            |                  0.138915  |                        0.141626  |
| seasonal_tmin            |                  0.0888035 |                        0.111014  |
| pct_urban                |                  0.37544   |                        0.0994008 |
| bio15_precip_seasonality |                  0.0507663 |                        0.0985803 |
| bio4_temp_seasonality    |                  0.10573   |                        0.088227  |
| pct_forest               |                  0.0380704 |                        0.0863009 |
| seasonal_precip          |                  0.0513158 |                        0.0792816 |
| pct_grassland_shrub      |                  0.052925  |                        0.0788933 |
| pct_wetland              |                  0.040226  |                        0.0756597 |
| pct_agriculture          |                  0.0361005 |                        0.0734449 |
| pct_water                |                  0.0217077 |                        0.0675714 |
