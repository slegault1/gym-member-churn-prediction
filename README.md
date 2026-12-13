# gym-member-churn-prediction
# Gym member churn prediction for Equinox Chestnut Hill
Sarah Legault · ISOM 835

## Project links
* **Notebook:** `Legault_notebook.ipynb` (run top-to-bottom in Google Colab with outputs visible)
* **Decision memo:** `Legault_memo.pdf` (two-page memo to Christian Romano, General Manager, Equinox Chestnut Hill)
* **Visualizations:** `visualizations/` (calibration plot and SHAP waterfall case charts)

## The decision
At the start of a billing cycle, the General Manager at Equinox Chestnut Hill needs to know which active members are at elevated risk of canceling over the next 30 days so staff can provide supportive retention outreach—such as a check-in, guest pass, or complimentary personal training touchpoint—before a member disengages. Our recommendation is to flag members at or above a 10% calibrated churn risk (or work down the ranked top list when outreach bandwidth is capped) and pilot the workflow on a live billing cohort before scaling spend.

| Model / Rule | Test PR-AUC | Test ROC-AUC | Calibration (Brier) |
| :--- | :---: | :---: | :---: |
| Most-frequent baseline | 0.267 | 0.500 | — |
| Default `HistGradientBoostingClassifier` | 1.000 | 1.000 | — |
| CV-tuned + calibrated boosting | 1.000 | 1.000 | 0.026 (0.013 raw) |

With 150 total rows (30 test rows, 8 actual churners), near-perfect test scores carry small-sample overfitting risk. We also flag that monthly visit counts must reflect true pre-decision attendance in billing records rather than post-notice drop-offs.

## Data and validation
We used `gym_members_dataset.csv` (150 rows, 15 columns; 26% historical churn rate, 39 churned members) with binary `Churn` as the target. We dropped `Member_ID`, `Name`, `Address`, `Phone_Number`, `Join_Date`, and `Last_Visit_Date` to remove PII/identifiers and prevent post-outcome or stale-date leakage, retaining eight pre-decision features (`Age`, `Gender`, `Membership_Type`, `Favorite_Exercise`, `Avg_Workout_Duration_Min`, `Avg_Calories_Burned`, `Total_Weight_Lifted_kg`, and `Visits_Per_Month`).

We performed an 80/20 stratified split (`120` train, `30` test) before fitting any transformers. Inside a training-only `ColumnTransformer` (median imputation for numeric columns; constant imputation plus ordinal encoding for categorical columns), we tuned `HistGradientBoostingClassifier` across 5-fold `StratifiedKFold` `RandomizedSearchCV` (`n_iter=12`, scoring `average_precision`; best params: `learning_rate=0.05`, `max_leaf_nodes=7`, `min_samples_leaf=10`) and applied 5-fold sigmoid calibration via `CalibratedClassifierCV`.

## Decision scenario
Using illustrative club planning assumptions of a $50 proactive retention touchpoint and $450 net value preserved per saved member, the break-even probability threshold is 10%. On the 30-member test split, flagging members at or above 10% yields `TP = 8, FP = 5, FN = 0, TN = 17`—catching all 8 churners with 5 false alarms for an estimated net value of $2,950 ($3,600 saved minus $650 outreach cost). All top 8 ranked test members were actual churners. Because $50 and $450 are illustrative planning figures rather than results from a controlled trial, actual savings require live pilot measurement.

## Trust, slices, and how to run
We inspect SHAP waterfall explanations for confident positive (Row 5: 88% risk, driven by 7 monthly visits), confident negative (Row 6: 4% risk, driven by 20 monthly visits), and borderline/missing-visit cases (Row 26: 33% risk despite missing monthly visits, pushed up by a 118-minute workout). Under a 0.50 cutoff, missed churners appeared on `Favorite_Exercise == 'Treadmill'` (`n = 3`, `FNR = 1.000`), `Gender == 'Female'` (`n = 15`, `FNR = 0.250`), and `Membership_Type == 'Monthly'` (`n = 15`, `FNR = 0.200`), whereas the 10% break-even cutoff left zero test false negatives across slices at the cost of five extra touches. Scores are for supportive outreach only, not automated cancellations or pricing changes.

To run: open `Legault_notebook.ipynb` in Google Colab, ensure `gym_members_dataset.csv` is accessible (via Google Drive or upload), and select **Runtime → Restart session and run all**.

AI assistance was used for drafting, code support, and polish, with all final decisions and metrics verified in the executed notebook.
