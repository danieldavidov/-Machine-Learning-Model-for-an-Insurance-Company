# Predicting Annual Claim Costs in Car Insurance

> **TODO (draft):** lines marked TODO are open points. Delete every TODO line before submission.

An end-to-end machine learning project that predicts `annual_claim_cost` (in ₪) for a car insurance driver in the coming policy year. The model uses **only information known before the contract is signed**, so it can be used for pricing.

Final project, Machine Learning course (lecturer: Chen Hajaj). Team: Daniel Davidov, Elyashiv Suner.

## Repository Contents

| File | Description |
|---|---|
| `notebook.ipynb` | Full code: data cleaning, `prepare_data`, feature engineering, Elastic Net and Random Forest, 10-fold CV, complexity curve, error analysis and fairness analysis, with Markdown explanations |
| `model.pkl` | The trained Elastic Net model (scikit-learn pipeline, saved with pickle) |
| `dataset_class.csv` | The training data: 45,000 drivers × 30 columns |
| `requirements.txt` | Python libraries with exact versions |
| `report.pdf` | The project report |

> **TODO:** the notebook is currently named `Machine Learning Model for an Insurance Company.ipynb`, and the guidelines expect `notebook.ipynb`. Rename it or update this table.
> **TODO:** `model.pkl` is currently inside the folder `תיקיית הקצבים של המולדים/`. Move it next to the notebook.
> **TODO:** the guidelines call the data file `dataset.csv`; ours is `dataset_class.csv`. Decide which name to use (the notebook reads it in its first code cell).

## Installation

Requires **Python 3.10 or later**.

```bash
pip install -r requirements.txt
```

`model.pkl` was saved with scikit-learn 1.5.1. Loading it with a different scikit-learn version may fail, so please use the versions in `requirements.txt`.

## How to Run

1. Place `dataset_class.csv` in the same folder as the notebook.
2. Open the notebook in Jupyter and run **Kernel → Restart & Run All**.

The notebook runs end-to-end with `random_state=42` everywhere, so the results are reproducible. The grid searches take several minutes (the Random Forest search alone takes about 8 minutes on a 12-core laptop).

> **TODO:** set all `RUN_...` flags to `True` before submission, so the notebook trains everything from scratch and does not depend on local `.joblib` files. Then measure the full run time and write it here.

## Using the Model on New Drivers

The test chain is: raw CSV → `prepare_data` → `model.predict`. `prepare_data` is defined in the notebook (chapter 5); run that cell first, then:

```python
import pickle
import pandas as pd

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

df_test = pd.read_csv('new_drivers.csv')   # same columns as the dataset, without annual_claim_cost
X = prepare_data(df_test)
y_pred = model.predict(X)
```

`prepare_data(df)` takes a raw DataFrame and returns a processed one. It is deterministic and learns nothing from the data: it fixes invalid values (turning them into `NaN`), unifies inconsistent spellings, and builds the engineered features. It never drops rows, and it works both on a single row and on a file without the target column. Everything that learns from the data (filling missing values, scaling, one-hot encoding) happens inside the scikit-learn pipeline.

> **TODO:** decide whether the lecturer should copy `prepare_data` from the notebook, or whether we also provide it in a separate `.py` file.

## Model Description

**Preventing data leakage.** We removed every column that is only known after the policy starts (`current_premium`, `claim_count`, `at_fault`, `days_to_settlement`, `police_report_filed`), plus the identifiers `customer_id_hash` and `agent_code`. Every step that learns from the data runs inside the pipeline, so it is fitted only on the training folds.

**Evaluation.** A fixed 80/20 train/test split (`random_state=42`). All tuning was done with 10-fold cross-validation on the 80%. The 20% test set was used once, at the end, for both models together.

**Engineered features (7):** `license_to_age_ratio`, `log_vehicle_value`, `age_group`, `new_driver`, `young_sports`, `claims_rate`, `log_km`.

**Elastic Net (the submitted model, `model.pkl`).**
- Numeric features: median imputation with missing-value indicators, then standardization.
- Categorical features: most-frequent imputation, then one-hot encoding.
- Degree-2 polynomial features for `driver_age`, `annual_km_estimated`, `vehicle_value` and `prior_claims_5y`.
- Predictions are clipped at 0, because a claim cost cannot be negative.
- Chosen by grid search: `alpha=0.001`, `l1_ratio=1.0`.

**Random Forest (for comparison).** Same preprocessing without scaling; `min_samples_leaf=20`, chosen from a complexity curve over {1, 5, 20, 60, 200, 500}.

**Results**

| Model | CV RMSE | Test RMSE | CV MAE | Test MAE | CV R² | Test R² |
|---|---|---|---|---|---|---|
| Elastic Net (final) | 6,491 | 6,825 | 3,460 | 3,593 | 0.242 | 0.243 |
| Random Forest (leaf=20) | 6,451 | 6,723 | 3,435 | 3,554 | 0.251 | 0.266 |
| Baseline (train mean) | – | 7,848 | – | 4,282 | – | 0.000 |

The Random Forest is slightly better, but the assignment requires submitting the Elastic Net as `model.pkl`. The test RMSE is higher than the CV RMSE because the test set has a wider spread of costs (standard deviation 7,846 vs. 7,476 ₪); the R² values, which account for that spread, are almost identical.
