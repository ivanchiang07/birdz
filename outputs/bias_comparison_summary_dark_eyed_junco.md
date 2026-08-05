# Bias Comparison: Naive Random Background vs. Target-Group Background (Dark-eyed Junco)

- Predicted-surface correlation (A vs. B): 0.333
- Mean absolute difference in predicted suitability: 0.431
- Grid points compared: 53540

## Feature importance comparison

| feature                  |   importance_model_a_naive |   importance_model_b_targetgroup |
|:-------------------------|---------------------------:|---------------------------------:|
| seasonal_tmin            |                  0.0596455 |                        0.130251  |
| seasonal_tmax            |                  0.0589265 |                        0.116803  |
| pct_forest               |                  0.0626578 |                        0.110322  |
| bio15_precip_seasonality |                  0.123247  |                        0.0942432 |
| bio4_temp_seasonality    |                  0.152421  |                        0.0941416 |
| pct_urban                |                  0.290305  |                        0.0884357 |
| seasonal_precip          |                  0.0538873 |                        0.0818187 |
| pct_wetland              |                  0.0313579 |                        0.0817067 |
| pct_agriculture          |                  0.0721746 |                        0.0679499 |
| pct_grassland_shrub      |                  0.0662406 |                        0.0672346 |
| pct_water                |                  0.0291367 |                        0.0670943 |
