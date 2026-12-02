"""
CampusPulse - Step 2: Residual cleanup, duplicate removal, outlier flagging,
feature engineering, encoding, scaling and feature selection.

Input : cleaned_dataset.csv (output of data_cleaning_simple.py)
Output: outputs/data/analysis_dataset.csv   (human-readable, engineered features)
        outputs/data/ml_ready_dataset.csv   (encoded + scaled, for inspection)
        outputs/results/preprocessing_log.json
        outputs/results/feature_selection.csv
"""
import re
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.preprocessing import StandardScaler

from common import (CLEANED_FILE, ANALYSIS_FILE, ML_READY_FILE, RES,
                    ensure_dirs, save_json)

CATEGORICAL = ["gender", "stay_group", "campus", "course_group", "locality"]
NUMERIC = ["allowance", "age", "year"]


# ---------- residual standardisation (values the first script left behind) ----------
def fix_gender(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s.startswith("f"):
        return "Female"
    if s.startswith("m"):
        return "Male"
    return np.nan


def fix_course(v):
    """Merge course spelling variants (B Tech Computer Science, BTech CSE, Design ...)."""
    if pd.isna(v):
        return np.nan
    s = re.sub(r"[^a-z]", "", str(v).lower())
    if "pharma" in s:
        return "B.Pharma"
    if "bdes" in s or s == "design":
        return "B.Des"
    if "bba" in s:
        return "BBA"
    if "cyber" in s:
        return "BTech Cyber"
    if "aerospace" in s:
        return "BTech Aerospace"
    if "datascience" in s:
        return "BTech CSE Data Science"
    if "btech" in s or "computerscience" in s:
        return "BTech CS"
    return str(v).strip()


def course_group(c):
    if pd.isna(c):
        return np.nan
    return "BTech" if str(c).startswith("BTech") else c


def fix_stay(stay, locality):
    """Detailed accommodation label. Ambiguous 'Hostel' is resolved with locality when known."""
    if pd.isna(stay):
        return np.nan
    if stay == "Hostel":
        if locality == "In-campus":
            return "In-campus Hostel"
        if locality == "Out-campus":
            return "Out-campus Hostel"
        return "Hostel (unspecified)"
    if stay == "In-campus":
        return "In-campus Hostel"          # in-campus accommodation = hostel
    if stay == "Out-campus":
        return "Out-campus (unspecified)"
    return stay


def stay_group(s):
    """Coarse accommodation type used for statistical tests (needs reasonable group sizes)."""
    if pd.isna(s):
        return np.nan
    if "Hostel" in s and "/" not in s:
        return "Hostel"
    if s in ("Flat", "PG", "Home"):
        return s
    return "Other/Mixed"                    # PG/Hostel, Flat/PG, Out-campus (unspecified)


def main():
    ensure_dirs()
    df = pd.read_csv(CLEANED_FILE)
    log = {"records_in": int(len(df))}

    # 1. Duplicates (ignore the synthetic student_id)
    content_cols = [c for c in df.columns if c != "student_id"]
    dup_mask = df.duplicated(subset=content_cols, keep="first")
    log["duplicates_removed"] = int(dup_mask.sum())
    log["duplicate_ids_removed"] = df.loc[dup_mask, "student_id"].tolist()
    df[dup_mask].to_csv(RES / "removed_duplicates.csv", index=False)
    df = df[~dup_mask].reset_index(drop=True)
    log["records_after_dedup"] = int(len(df))

    # 2. Residual standardisation
    before = {c: int(df[c].nunique()) for c in ("gender", "course", "stay")}
    df["gender"] = df["gender"].apply(fix_gender)
    df["course"] = df["course"].apply(fix_course)
    df["course_group"] = df["course"].apply(course_group)
    df["stay_detail"] = [fix_stay(s, l) for s, l in zip(df["stay"], df["locality"])]
    df["stay_group"] = df["stay_detail"].apply(stay_group)
    after = {c: int(df[c].nunique()) for c in ("gender", "course", "stay_detail")}
    log["unique_values_before"] = before
    log["unique_values_after"] = after

    # 3. Integer-like columns
    df["age"] = df["age"].astype("float")
    df["year"] = df["year"].astype("float")

    # 4. Outlier flags
    #    Extreme outliers use the 3 x IQR fence (Tukey), a conservative rule that only
    #    removes values that are very unlikely to be genuine monthly spending.
    q1, q3 = df["expenditure"].quantile([0.25, 0.75])
    iqr = q3 - q1
    fence_hi = q3 + 3 * iqr
    df["expenditure_outlier"] = df["expenditure"] > fence_hi
    df["allowance_zero"] = df["allowance"] == 0
    log["expenditure_iqr_fence_hi"] = float(fence_hi)
    log["expenditure_outliers"] = df.loc[df["expenditure_outlier"],
                                         ["student_id", "allowance", "expenditure"]].to_dict("records")
    log["allowance_zero_ids"] = df.loc[df["allowance_zero"], "student_id"].tolist()
    log["expenditure_zero_ids"] = df.loc[df["expenditure"] == 0, "student_id"].tolist()

    # 5. Feature engineering (Unit IV: feature construction)
    df["spending_ratio"] = np.where(df["allowance"] > 0, df["expenditure"] / df["allowance"], np.nan)
    df["balance"] = df["allowance"] - df["expenditure"]
    df["overspender"] = (df["expenditure"] > df["allowance"]) & df["allowance"].notna() & df["expenditure"].notna()
    df.loc[df["allowance"].isna() | df["expenditure"].isna(), "overspender"] = False
    df["spending_category"] = pd.cut(
        df["spending_ratio"], bins=[-0.001, 0.8, 1.05, np.inf],
        labels=["Saver (<80% spent)", "Balanced (80-105%)", "Overspender (>105%)"])
    df["allowance_band"] = pd.cut(
        df["allowance"], bins=[-1, 5000, 10000, np.inf],
        labels=["Low (<=5k)", "Medium (5k-10k)", "High (>10k)"])
    df["student_year"] = df["year"]

    cols = ["student_id", "allowance", "expenditure", "spending_ratio", "balance", "overspender",
            "spending_category", "allowance_band", "expenditure_outlier", "allowance_zero",
            "stay", "stay_detail", "stay_group", "age", "gender", "locality", "campus",
            "year", "course", "course_group"]
    df = df[cols]
    df.to_csv(ANALYSIS_FILE, index=False)

    # 6. ML-ready table: rows with known, non-outlier expenditure
    m = df[df["expenditure"].notna() & ~df["expenditure_outlier"]].copy()
    log["ml_rows"] = int(len(m))
    num = m[NUMERIC].copy()
    num = num.fillna(num.median())                       # median imputation
    scaled = pd.DataFrame(StandardScaler().fit_transform(num),
                          columns=[f"{c}_scaled" for c in NUMERIC], index=m.index)
    cat = pd.get_dummies(m[CATEGORICAL].fillna("Unknown"), prefix=CATEGORICAL, dtype=int)
    ml = pd.concat([m[["student_id"]], scaled, cat, m[["expenditure"]]], axis=1)
    ml.to_csv(ML_READY_FILE, index=False)

    # 7. Feature selection (univariate F-test against expenditure)
    X = ml.drop(columns=["student_id", "expenditure"])
    sel = SelectKBest(f_regression, k="all").fit(X, ml["expenditure"])
    fs = pd.DataFrame({"feature": X.columns, "f_score": sel.scores_, "p_value": sel.pvalues_})
    fs = fs.sort_values("f_score", ascending=False).reset_index(drop=True)
    fs.to_csv(RES / "feature_selection.csv", index=False)

    # 8. Missing values after step 2
    miss = df.isna().sum()
    log["missing_after_step2"] = {k: int(v) for k, v in miss.items() if v > 0}
    save_json(log, "preprocessing_log.json")

    print(f"Records: {log['records_in']} -> {log['records_after_dedup']} after removing "
          f"{log['duplicates_removed']} duplicates ({', '.join(log['duplicate_ids_removed'])})")
    print("Unique values before/after:", before, "->", after)
    print("Extreme expenditure outliers:", log["expenditure_outliers"])
    print("ML-ready rows:", log["ml_rows"])
    print("\nTop features by F-score:\n", fs.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
