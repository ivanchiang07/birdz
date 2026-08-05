# Bias Comparison: Naive Random Background vs. Target-Group Background (American Robin)

- Predicted-surface correlation (A vs. B): 0.244
- Mean absolute difference in predicted suitability: 0.460
- Grid points compared: 53540

## Feature importance comparison

| feature                  |   importance_model_a_naive |   importance_model_b_targetgroup |
|:-------------------------|---------------------------:|---------------------------------:|
| bio4_temp_seasonality    |                  0.0732863 |                        0.121579  |
| pct_urban                |                  0.436517  |                        0.110311  |
| seasonal_tmin            |                  0.0363218 |                        0.100849  |
| bio15_precip_seasonality |                  0.0861548 |                        0.0993124 |
| seasonal_tmax            |                  0.0333143 |                        0.0915033 |
| pct_forest               |                  0.0563042 |                        0.0906589 |
| pct_grassland_shrub      |                  0.0826815 |                        0.0814805 |
| seasonal_precip          |                  0.0472288 |                        0.0802516 |
| pct_wetland              |                  0.0474243 |                        0.0781512 |
| pct_agriculture          |                  0.0696834 |                        0.0759986 |
| pct_water                |                  0.0310837 |                        0.0699043 |
