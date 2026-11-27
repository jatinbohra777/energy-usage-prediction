# Energy Usage Prediction

A machine learning regression project that predicts **appliance energy consumption (Wh)** from temperature, humidity, weather and time-of-day readings.

## Author

Jatin Bohra

## Background

This repository is my own rebuild of a team course project (AIML-23, with Sarthak Panwar and Devanshu Negi). This repository rebuilds the pipeline to fix the original version's issues: data leakage from preprocessing fit before the split, a random split on time-series data, outlier removal that dropped the high-usage peaks, and a bug in the MSE calculation.

## Dataset

`energy_usage.csv`: 14,000 records taken at 10-minute intervals.

| Group | Columns |
|---|---|
| Target | `Appliances` (Wh) |
| Indoor temperature | `T1`–`T5` |
| Indoor humidity | `RH_1`–`RH_5` |
| Weather | `T_out`, `RH_out`, `Press_mm_hg`, `Windspeed`, `Visibility`, `Tdewpoint` |
| Other | `lights`, plus `hour` and `month` taken from `date` |

## Notebooks

| Notebook | What it is |
|---|---|
| `rebuild.ipynb` | **Main notebook**: the corrected pipeline, explained step by step |
| `energy_usage_prediction.ipynb` | The original course version, kept for comparison |

## Pipeline (`rebuild.ipynb`)

1. **Data cleaning**: fix 36 dates with swapped day/month, merge 391 duplicate timestamps, drop 729 target values the 10 Wh meter can't produce, turn ~1,480 sensor glitches into missing values
2. **Time-ordered split**: train on Jan–Apr, test on May (no random shuffling of time-series data)
3. **EDA** on the training data only
4. **Baselines**: train median, and median by hour of day
5. **Pipelines** (imputer → scaler → model) fit on training data only, so there's no leakage
6. **Diagnosis of a season shift** and **relative features** that fix it
7. **Feature selection**: Forward Selection, Backward Elimination, PCA, with `TimeSeriesSplit` cross-validation
8. **Models**: Linear Regression, Random Forest, Gradient Boosting, plus log-target and absolute-error variants
9. **Tuning** with `RandomizedSearchCV` + `TimeSeriesSplit` on training data only
10. **Evaluation**: MAE (main metric), MSE, RMSE, R²

## Results (test period: May 2016)

| Model | MAE (Wh) | RMSE (Wh) | R² |
|---|---|---|---|
| Baseline: median by hour | 30.77 | 78.59 | 0.007 |
| Random Forest, raw features | 73.21 | 107.71 | −0.864 |
| Random Forest, relative features | 44.39 | 79.16 | −0.007 |
| **Gradient Boosting (tuned), relative features + previous reading** | **25.61** | **66.63** | **0.287** |

**Key findings**

- With a time-ordered split, models built on raw temperatures do **worse than the hour-of-day baseline**. In winter, a warm room means appliances are on; in May it means warm weather. The original random split hid this (same Random Forest: R² 0.36 random split vs −0.86 time split).
- Describing each room **relative to the house average** removes most of that error.
- Adding the **previous 10-minute reading** gives the only models that beat the baseline. The final model cuts MAE by about 17%.
- R² stays below 0.35. Appliance use depends on people's behaviour, which the sensors don't measure directly.

<details>
<summary>Original version results (random split, after IQR filtering; not comparable)</summary>

| Model | MAE (Wh) | RMSE (Wh) | R² |
|---|---|---|---|
| Linear Regression | 20.77 | 27.54 | 0.197 |
| Random Forest | 13.78 | 19.79 | 0.585 |
| Gradient Boosting | 16.56 | 23.00 | 0.440 |

These were measured on a random split after the IQR filter had removed 41% of rows, including every reading above ~175 Wh, so they can't be compared with the table above.
</details>

## How to run

```bash
pip install -r requirements.txt
jupyter notebook rebuild.ipynb
```

The tuning cell (Step 14) takes a few minutes. The trained model is saved as `energy_model.pkl`, which is not committed (see `.gitignore`).

## Future scope

- Occupancy or motion sensor data
- More lagged readings (20 and 30 minutes earlier)
- A full year of data so every season appears in training
- Rolling-origin evaluation instead of a single split
