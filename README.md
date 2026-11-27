# \# Energy Usage Prediction

# 

# A machine learning regression project that predicts \*\*appliance energy consumption (Wh)\*\* from temperature, humidity, weather and time-of-day readings.

# 

# \## Author

# Jatin Bohra

# 

# \## Background

# This repository is my own rebuild of a team course project (AIML-23,

# with Sarthak Panwar and Devanshu Negi). I rewrote the pipeline

# myself to fix the original version's issues: data leakage from

# preprocessing fit before the split, a random split on time-series data,

# outlier removal that dropped the high-usage peaks, and a bug in the MSE

# calculation.

# 

# \## Dataset

# `energy\_usage.csv`: 14,000 records taken at 10-minute intervals.

# 

# | Group | Columns |

# |---|---|

# | Target | `Appliances` (Wh) |

# | Indoor temperature | `T1`–`T5` |

# | Indoor humidity | `RH\_1`–`RH\_5` |

# | Weather | `T\_out`, `RH\_out`, `Press\_mm\_hg`, `Windspeed`, `Visibility`, `Tdewpoint` |

# | Other | `lights`, plus `hour` and `month` taken from `date` |

# 

# \## Pipeline

# 1\. \*\*EDA\*\*: distributions, correlation heatmap, average usage by hour and by month

# 2\. \*\*Cleaning\*\*: drop rows with no target, remove duplicates, fill missing values

# 3\. \*\*Outlier handling\*\*

# 4\. \*\*Scaling\*\*: `StandardScaler`

# 5\. \*\*Feature selection\*\*: Forward Selection, Backward Elimination, PCA

# 6\. \*\*Models\*\*: Linear Regression (baseline), Random Forest, Gradient Boosting

# 7\. \*\*Evaluation\*\*: MAE, RMSE, R²

# 

# \## Results from the original version (before fixes)

# | Model | MAE (Wh) | RMSE (Wh) | R² |

# |---|---|---|---|

# | Linear Regression | 20.77 | 27.54 | 0.197 |

# | Random Forest | 13.78 | 19.79 | 0.585 |

# | Gradient Boosting | 16.56 | 23.00 | 0.440 |

# 

# > These scores are likely too optimistic because of the leakage and random split described above. I'll add the rebuilt version's results here when they're ready.

# 

# \## How to run

# ```bash

# pip install -r requirements.txt

# jupyter notebook energy\_usage\_prediction.ipynb

# ```

# 

# \## Planned improvements

# \- Use a scikit-learn `Pipeline` so all preprocessing is fit on the training data only

# \- Split by time and tune settings with `TimeSeriesSplit`

# \- Log-transform the skewed target

# \- Add a simple median-prediction baseline to compare against

