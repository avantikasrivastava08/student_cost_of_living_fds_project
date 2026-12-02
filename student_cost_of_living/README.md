# CampusPulse - Student Financial Behaviour & Lifestyle Analytics

Complete data-science pipeline built on top of `data_cleaning_simple.py`.

## Run it
```bash
pip install -r requirements.txt
python run_all.py          # runs steps 2-6, ~20 seconds, writes everything to outputs/
streamlit run app.py       # interactive dashboard (needs streamlit >= 1.50 and plotly)
```
Keep the original CSV and `cleaned_dataset.csv` in this folder. If `cleaned_dataset.csv` is missing,
`run_all.py` runs `data_cleaning_simple.py` first.

## Files and how they map to the course plan
| File | What it does | Unit |
|---|---|---|
| `data_cleaning_simple.py` | Step 1: parse money/age/year, standardise text, anonymise (your script, unchanged) | III |
| `step2_feature_engineering.py` | Remove exact duplicates, merge leftover category variants, flag outliers (3xIQR), build Spending Ratio / Balance / groups, encode, scale, feature selection | III, IV |
| `step3_eda.py` | 12 figures + summary tables | III |
| `step4_statistical_analysis.py` | Descriptives, CIs, probabilities, paired / Welch t-tests, ANOVA + Tukey, correlation, chi-square (each with a non-parametric check) | II |
| `step5_machine_learning.py` | Least squares vs gradient descent, Linear/Ridge/Decision Tree/Random Forest/KNN with repeated CV, K-Means + elbow + silhouette + PCA | IV, V |
| `step6_insights.py` | Writes insights from the result files (nothing hard-coded) | - |
| `app.py` | Streamlit dashboard: Home, Data Quality, EDA, Statistics, Clusters, ML Models, Predict, Insights | III |
| `common.py`, `run_all.py` | Shared paths; pipeline runner | - |

Outputs: `outputs/data/` (analysis + ML-ready CSVs), `outputs/figures/` (18 PNGs),
`outputs/results/` (tables, `stats_report.md`, `insights.md`), `outputs/models/best_model.joblib`.

## Decisions you should know about
- **Duplicates:** 5 rows (STU081-085) were exact copies of earlier rows and were removed (85 -> 80).
- **Outlier:** STU017 (expenditure Rs 60,000, allowance Rs 5,000) is flagged and excluded from stats/ML. Other
  odd values (allowance 0, expenditure 0) are kept; spending ratio is blank when allowance is 0.
- **Missing values:** not dropped globally. Each test uses the rows it needs; models impute inside the
  cross-validation pipeline (median / "Unknown") to avoid data leakage.
- **Accommodation groups:** Hostel (in/out-campus), Flat, PG, Home, Other/Mixed. ANOVA/Tukey only use groups
  with n >= 5 (so Home and Other/Mixed are excluded there).
- **Models:** with ~70 usable rows, an allowance-only linear model performs as well as Random Forest. The
  dashboard deploys Random Forest because its input form uses all variables. Treat predictions as exploratory.
- **Reporting period:** the data does not say whether amounts are monthly or per semester. Confirm before presenting.

## Not verified here
`app.py` was written and smoke-tested with mocked Streamlit/Plotly (every page's data logic runs), but it has
not been rendered in a real browser. If you use an older Streamlit, replace `width="stretch"` with
`use_container_width=True`.
