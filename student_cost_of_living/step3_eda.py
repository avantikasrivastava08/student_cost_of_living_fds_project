"""
CampusPulse - Step 3: Exploratory Data Analysis (12 figures + summary tables).
Outputs: outputs/figures/*.png, outputs/results/eda_summary.csv, eda_group_summary.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import FIG, RES, ensure_dirs, load_analysis, modelling_rows

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = "viridis"
STAY_ORDER = ["Hostel", "Flat", "PG", "Home", "Other/Mixed"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("saved", name)


def main():
    ensure_dirs()
    full = load_analysis()
    df = modelling_rows(full)                     # drops unknown expenditure + extreme outlier
    ratio_df = df[df["spending_ratio"].notna()]

    # ---- summary tables ----
    num_cols = ["allowance", "expenditure", "spending_ratio", "balance", "age", "year"]
    summ = df[num_cols].describe().T
    summ["variance"] = df[num_cols].var()
    summ["median"] = df[num_cols].median()
    summ["mode"] = [df[c].mode().iloc[0] if not df[c].mode().empty else np.nan for c in num_cols]
    summ.to_csv(RES / "eda_summary.csv")

    rows = []
    for g in ["stay_group", "campus", "gender", "course_group", "year"]:
        t = df.groupby(g).agg(n=("expenditure", "size"),
                              mean_allowance=("allowance", "mean"),
                              mean_expenditure=("expenditure", "mean"),
                              median_expenditure=("expenditure", "median"),
                              mean_spending_ratio=("spending_ratio", "mean")).reset_index()
        t.insert(0, "grouping", g)
        t = t.rename(columns={g: "group"})
        t["group"] = t["group"].astype(str)
        rows.append(t)
    pd.concat(rows).round(2).to_csv(RES / "eda_group_summary.csv", index=False)

    # 1. Allowance distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(df["allowance"].dropna(), bins=12, kde=True, color="#3b6ea5", ax=ax)
    ax.axvline(df["allowance"].mean(), color="red", ls="--", label=f"Mean = {df['allowance'].mean():,.0f}")
    ax.axvline(df["allowance"].median(), color="green", ls=":", label=f"Median = {df['allowance'].median():,.0f}")
    ax.set(title="Distribution of Student Allowance", xlabel="Allowance (Rs)")
    ax.legend()
    save(fig, "01_allowance_distribution.png")

    # 2. Expenditure distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(df["expenditure"], bins=12, kde=True, color="#e07b39", ax=ax)
    ax.axvline(df["expenditure"].mean(), color="red", ls="--", label=f"Mean = {df['expenditure'].mean():,.0f}")
    ax.axvline(df["expenditure"].median(), color="green", ls=":", label=f"Median = {df['expenditure'].median():,.0f}")
    ax.set(title="Distribution of Student Expenditure (extreme outlier excluded)", xlabel="Expenditure (Rs)")
    ax.legend()
    save(fig, "02_expenditure_distribution.png")

    # 3. Expenditure by accommodation (box + points)
    d = df.dropna(subset=["stay_group"])
    order = [s for s in STAY_ORDER if s in d["stay_group"].unique()]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=d, x="stay_group", y="expenditure", order=order, hue="stay_group",
                palette=PALETTE, legend=False, ax=ax)
    sns.stripplot(data=d, x="stay_group", y="expenditure", order=order, color="black", size=3, alpha=.5, ax=ax)
    ns = d["stay_group"].value_counts()
    ax.set_xticks(range(len(order)), [f"{s}\n(n={ns[s]})" for s in order])
    ax.set(title="Expenditure by Accommodation Type", xlabel="", ylabel="Expenditure (Rs)")
    save(fig, "03_expenditure_by_accommodation.png")

    # 4. Average expenditure vs allowance by accommodation (bar)
    g = d.groupby("stay_group")[["allowance", "expenditure"]].mean().reindex(order).reset_index()
    gm = g.melt(id_vars="stay_group", var_name="measure", value_name="Rs")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=gm, x="stay_group", y="Rs", hue="measure", palette=["#3b6ea5", "#e07b39"], ax=ax)
    ax.set(title="Average Allowance vs Expenditure by Accommodation", xlabel="", ylabel="Average (Rs)")
    save(fig, "04_avg_allowance_vs_expenditure_by_stay.png")

    # 5. Expenditure by campus
    c = df.dropna(subset=["campus"])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.boxplot(data=c, x="campus", y="expenditure", hue="campus", palette="Set2", legend=False, ax=ax)
    sns.stripplot(data=c, x="campus", y="expenditure", color="black", size=3, alpha=.5, ax=ax)
    nc = c["campus"].value_counts()
    ax.set_xticks(range(len(nc.index)), [f"{k}\n(n={nc[k]})" for k in sorted(nc.index)])
    ax.set(title="Expenditure by Campus", xlabel="", ylabel="Expenditure (Rs)")
    save(fig, "05_expenditure_by_campus.png")

    # 6. Allowance vs expenditure scatter + regression + y=x
    s = df.dropna(subset=["allowance", "expenditure"])
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(data=s, x="allowance", y="expenditure", hue="stay_group", style="stay_group", s=70, ax=ax)
    sns.regplot(data=s, x="allowance", y="expenditure", scatter=False, color="black",
                line_kws={"lw": 1.5}, ax=ax)
    lim = [0, max(s["allowance"].max(), s["expenditure"].max()) * 1.05]
    ax.plot(lim, lim, "r--", lw=1, label="Spend = Allowance")
    ax.set(title="Allowance vs Expenditure", xlabel="Allowance (Rs)", ylabel="Expenditure (Rs)")
    ax.legend(fontsize=8)
    save(fig, "06_allowance_vs_expenditure_scatter.png")

    # 7. Correlation heatmap
    corr_cols = ["allowance", "expenditure", "spending_ratio", "balance", "age", "year"]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Heatmap (Pearson)")
    save(fig, "07_correlation_heatmap.png")

    # 8. Box plots for outlier analysis (uses ALL rows to show what was removed)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, col in zip(axes, ["allowance", "expenditure", "spending_ratio"]):
        sns.boxplot(y=full[col], color="#9ecae1", ax=ax)
        out = full.loc[full["expenditure_outlier"], col]
        ax.scatter([0] * len(out), out, color="red", zorder=5, label="Flagged outlier")
        ax.set_title(col.replace("_", " ").title())
        ax.set_ylabel("")
    axes[0].legend()
    fig.suptitle("Outlier Analysis (all records, flagged extreme outlier in red)")
    save(fig, "08_outlier_boxplots.png")

    # 9. Spending ratio by accommodation
    r = ratio_df.dropna(subset=["stay_group"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=r, x="stay_group", y="spending_ratio",
                order=[s_ for s_ in STAY_ORDER if s_ in r["stay_group"].unique()],
                hue="stay_group", palette=PALETTE, legend=False, ax=ax)
    ax.axhline(1, color="red", ls="--", label="Spends exactly the allowance")
    ax.set(title="Spending Ratio (Expenditure / Allowance) by Accommodation", xlabel="", ylabel="Spending ratio")
    ax.legend()
    save(fig, "09_spending_ratio_by_accommodation.png")

    # 10. Expenditure by year of study
    y = df.dropna(subset=["year"]).copy()
    y["year"] = y["year"].astype(int)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=y, x="year", y="expenditure", hue="year", palette="mako", errorbar=("ci", 95),
                legend=False, ax=ax)
    ax.set(title="Average Expenditure by Year of Study (95% CI)", xlabel="Year", ylabel="Expenditure (Rs)")
    save(fig, "10_expenditure_by_year.png")

    # 11. Expenditure by course group & gender
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cg = df.dropna(subset=["course_group"])
    sns.barplot(data=cg, x="course_group", y="expenditure", hue="course_group", palette="Set2",
                errorbar=("ci", 95), legend=False, ax=axes[0])
    axes[0].set(title="Average Expenditure by Course", xlabel="", ylabel="Expenditure (Rs)")
    gd = df.dropna(subset=["gender"])
    sns.barplot(data=gd, x="gender", y="expenditure", hue="gender", palette="pastel",
                errorbar=("ci", 95), legend=False, ax=axes[1])
    axes[1].set(title="Average Expenditure by Gender", xlabel="", ylabel="")
    save(fig, "11_expenditure_by_course_gender.png")

    # 12. Spending behaviour categories + missing values
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cat_counts = df["spending_category"].value_counts().reindex(
        ["Saver (<80% spent)", "Balanced (80-105%)", "Overspender (>105%)"])
    axes[0].bar(range(3), cat_counts.values, color=["#2ca02c", "#1f77b4", "#d62728"])
    axes[0].set_xticks(range(3), ["Saver\n(<80%)", "Balanced\n(80-105%)", "Overspender\n(>105%)"])
    axes[0].set(title="Spending Behaviour Categories", ylabel="Students")
    for i, v in enumerate(cat_counts.values):
        axes[0].text(i, v + 0.3, int(v), ha="center")
    miss = full.drop(columns=["student_id"]).isna().sum()
    miss = miss[miss > 0].sort_values()
    axes[1].barh(miss.index, miss.values, color="#7f7f7f")
    axes[1].set(title="Missing Values per Column (after de-duplication)", xlabel="Missing records")
    save(fig, "12_spending_categories_and_missing.png")


if __name__ == "__main__":
    main()
