# מוסכמות, קוד מרכזי וסביבה

המוסכמות כאן **מחייבות**, כדי שההשוואות בין המודלים יישארו הוגנות. הקוד במחברת הראשית הוא מקור האמת. אם יש פער בין הקובץ הזה למחברת, המחברת קובעת, ויש לעדכן את הקובץ.

## שמות ומשתנים
| משתנה | תוכן |
|---|---|
| `df` / `df_clean` / `df_fe` | גולמי / מנוקה (עם המטרה, בלי `agent_code`) / מנוקה + 7 פיצ'רים |
| `y` | `df_clean['annual_claim_cost']` (זהה ל־df) |
| `X_base`, `X_base_train/test`, `y_train/test` | מודל בסיס, מתוך `df_clean` |
| `X_fe = prepare_data(df)`; `X_fe_train/test`, `y_fe_train/test` | מודל עם פיצ'רים; אותה חלוקה בדיוק (נבדק: האינדקסים ו־y זהים) |
| `cat_cols` / `num_cols` | 6 קטגוריאליות / 16 מספריות (בסיס) |
| `cat_cols_fe` / `num_cols_fe` | `cat_cols + ['age_group']` (7) / 22 מספריות |
| `num_pipeline`, `cat_pipeline`, `preprocessor(_fe)`, `en_pipeline(_fe)` | ראו הקוד בהמשך; השלבים נקראים `'preprocessor'` ו־`'model'` |
| `cv`, `param_grid`, `scoring` | משותפים לכל המודלים, מוגדרים פעם אחת |
| `en_search` / `en_search_fe` | GridSearchCV; נשמרים ב־`en_search_base.joblib` / `en_search_fe.joblib` |
| `summary_table(_fe)`, `comparison`, `fold_comparison` | טבלאות תוצאות |
| `forbidden` | רשימת העמודות האסורות, לבדיקה |

## CV, רשת ו־scoring
```python
cv = KFold(n_splits=10, shuffle=True, random_state=42)
param_grid = {'model__alpha': [0.001, 0.01, 0.1, 1, 10, 100],
              'model__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]}
scoring = {'rmse': 'neg_root_mean_squared_error',
           'mae': 'neg_mean_absolute_error', 'r2': 'r2'}
```

## Pipeline של Elastic Net
```python
num_pipeline = Pipeline([('imputer', SimpleImputer(strategy='median', add_indicator=True)),
                         ('scaler', StandardScaler())])
cat_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                         ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))])
preprocessor_fe = ColumnTransformer([('num', num_pipeline, num_cols_fe),
                                     ('cat', cat_pipeline, cat_cols_fe)])
en_pipeline_fe = Pipeline([('preprocessor', preprocessor_fe),
                           ('model', ElasticNet(max_iter=10000))])
```

## GridSearch עם שמירה וטעינה
```python
RUN_SEARCH_FE = False   # True = train and save | False = load
if RUN_SEARCH_FE:
    en_search_fe = GridSearchCV(en_pipeline_fe, param_grid, cv=cv, scoring=scoring,
                                refit='rmse', return_train_score=True, n_jobs=-1)
    en_search_fe.fit(X_fe_train, y_fe_train)
    joblib.dump(en_search_fe, 'en_search_fe.joblib')
else:
    en_search_fe = joblib.load('en_search_fe.joblib')
```
לפני ההגשה: כל דגלי RUN חוזרים ל־True, ומריצים Restart & Run All.

## קריאת תוצאות לכל fold (אותו מבנה לכל מודל)
`split{i}_test_{metric}[best_index_]` עבור i=0..9, כפול ‏−1 ל־RMSE ול־MAE. מחשבים mean, std (`np.std`, כמו sklearn), median, min, max; משווים `mean_train_rmse` מול `mean_test_rmse`; ו־pivot של RMSE לפי alpha × l1_ratio.

מקדמים: `best_estimator_.named_steps['preprocessor'].get_feature_names_out()` יחד עם `named_steps['model'].coef_`. קטגוריות ייחוס: `onehot.categories_` ו־`onehot.drop_idx_`.

## Random Forest (סעיף 5, אלישיב). מפרט מוסכם
- אותו split ואותו `cv`.
- preprocessor בלי scaler, ו־OneHot **בלי** drop (D-11). ה־imputer זהה.
- `RandomForestRegressor(n_estimators=200, random_state=42)`.
- `param_grid = {'model__min_samples_leaf': [1, 5, 20, 60, 200, 500]}`.
- `GridSearchCV` עם `scoring`, ‏`refit='rmse'`, ‏`return_train_score=True`, ‏`n_jobs=-1` (רק שם).
- גרף אחד עם ציר x לוגריתמי: RMSE אימון, RMSE ב־CV, וקו אופקי של RMSE לחיזוי הממוצע. ערכו הוא `np.std(y_fe_train)` (ddof=0, D-18). (כ־7,552 היא סטיית התקן של כל `y`, 45,000 השורות, ולא של `y_train`.) תשובות לשאלות א–ד.
- `feature_importances_` (impurity-based). התוצאות נשמרות ל־`results_rf.csv`.
- כדאי לבדוק זמן ריצה קודם עם `n_estimators=50` ו־3 folds. קובץ ה־joblib של RF לא נכנס ל־Git.

## prepare_data (העתק של הגרסה במחברת מ־3.12.2026; המחברת היא מקור האמת)
```python
import numpy as np
import pandas as pd


def prepare_data(df):
    """
    Clean the raw insurance data and add engineered features.
    Row-level, deterministic steps only (nothing is learned from the data):
    - never drops rows
    - invalid / unknown values become NaN (filled later by the imputer inside the Pipeline)
    """
    data = df.copy()

    # ---------- Part 1: drop columns that do not enter the model ----------
    cols_to_drop = ['customer_id_hash',                       # ID
                    'current_premium', 'claim_count', 'at_fault',
                    'days_to_settlement', 'police_report_filed',  # leakage
                    'agent_code',                             # administrative
                    'annual_claim_cost']                      # target (if present)
    data = data.drop(columns=cols_to_drop, errors='ignore')

    # ---------- Part 2: cleaning ----------
    numeric_cols = ['region_density', 'winter_severity', 'driver_age', 'license_years',
                    'prior_claims_5y', 'no_claims_years', 'violations_3y', 'vehicle_age',
                    'engine_hp', 'safety_features_count', 'annual_km_estimated',
                    'pct_intercity', 'pct_night_driving']

    # numbers stored as text -> numeric; unreadable values -> NaN; negative values -> NaN
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')
        data[col] = data[col].where(data[col] >= 0)

    # percentages must be between 0 and 100
    for col in ['pct_intercity', 'pct_night_driving']:
        data[col] = data[col].where(data[col] <= 100)

    # a driver must be at least 16 years old
    data['driver_age'] = data['driver_age'].where(data['driver_age'] >= 16)

    # gender: any spelling of male/female (incl. man/woman) -> 1/0, anything else -> NaN
    data['gender'] = (data['gender'].astype(str)
                      .str.strip().str.lower().str[0]
                      .map({'m': 1, 'f': 0, 'w': 0}))

    # vehicle value: remove thousands separators, convert to numeric
    data['vehicle_value'] = pd.to_numeric(
        data['vehicle_value'].astype(str).str.replace(',', '').str.strip(),
        errors='coerce')
    data['vehicle_value'] = data['vehicle_value'].where(data['vehicle_value'] > 0)

    # telematics: only 0/1 are valid (e.g. 2 -> NaN)
    data['has_telematics'] = pd.to_numeric(
        data['has_telematics'], errors='coerce').map({0: 0, 1: 1})

    # annual km: placeholder codes (999999, -1, 0 ...) -> NaN
    km = data['annual_km_estimated']
    data['annual_km_estimated'] = km.where((km > 0) & (km <= 900000))

    # license years: impossible values (licensed before age 17) -> age minus median licensing age (18)
    impossible = data['license_years'] > data['driver_age'] - 17
    data['license_years'] = data['license_years'].mask(
        impossible, (data['driver_age'] - 18).clip(lower=0))

    # claim-free years cannot exceed license years
    data['no_claims_years'] = data['no_claims_years'].clip(upper=data['license_years'])

    # prior claims: new drivers (license years = 0) have no claim history -> 0
    new_driver_missing = (data['license_years'] == 0) & data['prior_claims_5y'].isna()
    data.loc[new_driver_missing, 'prior_claims_5y'] = 0

    # ---------- Part 3: engineered features ----------
    # 1. license-to-age ratio
    data['license_to_age_ratio'] = (
        data['license_years'] / np.maximum(data['driver_age'] - 17, 1)).clip(0, 1)

    # 2. log of vehicle value
    data['log_vehicle_value'] = np.log1p(
        data['vehicle_value'].where(data['vehicle_value'] > 0))

    # 3. age groups (binning)
    age_bins = [16, 25, 35, 45, 55, 65, 75, np.inf]
    age_labels = ['16-24', '25-34', '35-44', '45-54', '55-64', '65-74', '75+']
    data['age_group'] = pd.cut(data['driver_age'], bins=age_bins,
                               labels=age_labels, right=False).astype(object)

    # 4. new driver flag (license < 3 years)
    data['new_driver'] = (data['license_years'] < 3).astype(float).where(
        data['license_years'].notna())

    # 5. young driver x sports car
    is_young = data['driver_age'] < 25
    is_sports = data['vehicle_type'].astype(str).str.strip().str.lower() == 'sports'
    known = data['driver_age'].notna() & data['vehicle_type'].notna()
    data['young_sports'] = (is_young & is_sports).astype(float).where(known)

    # 6. prior claims rate (claims per year of exposure in the last 5 years)
    data['claims_rate'] = data['prior_claims_5y'] / (data['license_years'].clip(0, 5) + 1)

    # 7. log of annual km
    data['log_km'] = np.log1p(data['annual_km_estimated'])

    return data
```

## סביבה וכלים
- Python ב־JupyterLab דרך Anaconda. ספריות: pandas, numpy, scikit-learn, matplotlib, scipy (`norm`), joblib.
- כלים מהמצגות קודם, לפי סדר הלימוד. כלים שלא נלמדו ושומשו (כל אחד עם הצדקה): `.map`, `pd.to_numeric`, `SimpleImputer`, `scipy.stats.norm`, `joblib`; ‏`TransformedTargetRegressor` רק בניסוי.
- **מקורות הקורס** (בתיקייה `course/`):
  - Lecture1: מבוא, עבודה עם דאטה, הכנה, חלוקה ו־scaling.
  - L02: רגרסיה פשוטה, OLS ו־gradient descent.
  - L03: רגרסיה מרובה, רגולריזציה (Ridge, LASSO, Elastic Net), בחירת פיצ'רים; תרגול עם statsmodels.
  - L04: רגרסיה פולינומית, overfitting, held-out, CV ו־GridSearchCV.
  - L05: עצים ו־Random Forest, ‏ColumnTransformer, ‏OOB ו־feature importance.
  - L06: סיווג, accuracy/precision/recall/F1, ‏ROC ו־PR, concept drift, **data leakage ו־Pipelines**. רלוונטי לסעיף 6.5 (precision/recall לנהג יקר) ולסעיף ה־leakage בדוח.
  - `lecture_summaries.md`: סיכומי AI של הקלטות הרצאות 1–7 (הרצאה 7: KNN, אין לה מצגת). מה שנאמר בכיתה ולא בהכרח בשקף. עזר בלבד; לפני ציטוט לוודא מול השקף.
