"""
CampusPulse - Step 6: Generate data-driven insights (numbers come from the result files,
nothing is hard-coded). Output: outputs/results/insights.md and insights.json
"""
import pandas as pd

from common import RES, ensure_dirs, load_analysis, load_json, modelling_rows, save_json


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    ensure_dirs()
    full = load_analysis()
    df = modelling_rows(full)
    log = load_json("preprocessing_log.json")
    st = load_json("stats_summary.json")
    ml = load_json("ml_summary.json")
    tests = {t["test"]: t for t in st["tests"]}
    ins = []   # (title, text)

    # --- spending level
    lo, hi = st["expenditure_ci95"]
    ins.append(("Typical spending",
                f"Average reported expenditure is Rs {st['expenditure_mean']:,.0f} "
                f"(95% CI Rs {lo:,.0f} to Rs {hi:,.0f}), median Rs {df['expenditure'].median():,.0f}, "
                f"based on {len(df)} students."))

    # --- accommodation
    g = df.dropna(subset=["stay_group"]).groupby("stay_group")["expenditure"].agg(["mean", "size"])
    g = g[g["size"] >= 5].sort_values("mean", ascending=False)
    anova = tests.get("One-way ANOVA: expenditure across accommodation types")
    hf = tests.get("Independent t-test: Hostel vs Flat expenditure")
    txt = (f"{g.index[0]} students spend the most (Rs {g['mean'].iloc[0]:,.0f} on average) and "
           f"{g.index[-1]} students the least (Rs {g['mean'].iloc[-1]:,.0f}).")
    if anova:
        txt += (f" Expenditure differs across accommodation types (ANOVA {pval(anova['p_value'])}, "
                f"eta squared = {anova['effect_size']:.2f}).")
    if hf:
        txt += (f" Hostel vs Flat: {pval(hf['p_value'])}, Cohen's d = {abs(hf['effect_size']):.2f} "
                f"({'large' if abs(hf['effect_size']) >= 0.8 else 'moderate'} effect).")
    ins.append(("Accommodation matters", txt))

    # --- ratio vs level (confounding with allowance)
    hr = tests.get("Independent t-test: Hostel vs Flat spending ratio")
    if hr:
        ins.append(("But mostly through allowance",
                    f"Hostel and Flat students do not clearly differ in the share of allowance they spend "
                    f"(spending ratio test {pval(hr['p_value'])}; non-parametric {pval(hr['robust_p_value'])}). "
                    "Their expenditure gap largely reflects the allowance gap, so accommodation type and "
                    "allowance are entangled in this sample."))

    # --- allowance vs expenditure
    c = st["correlation_allowance_expenditure"]
    gd = ml["gradient_descent"]["least_squares"]
    ins.append(("Allowance drives expenditure",
                f"Allowance and expenditure are strongly correlated (Pearson r = {c['pearson_r']:.2f}, "
                f"{pval(c['pearson_p'])}). Each extra Rs 1,000 of allowance is associated with about "
                f"Rs {gd['slope'] * 1000:,.0f} more expenditure."))

    # --- budget behaviour
    pt = tests.get("Paired t-test (one-tailed): expenditure vs allowance")
    probs = st["probabilities"]
    cats = df["spending_category"].value_counts()
    tot = cats.sum()
    ins.append(("Budget behaviour",
                f"On average students spend roughly what they receive (paired one-tailed test {pval(pt['p_value'])}), "
                f"but individuals differ: {probs['P(expenditure > allowance) - empirical']:.0%} spend more than "
                f"their allowance, {cats.get('Saver (<80% spent)', 0) / tot:.0%} spend under 80% of it "
                f"and {cats.get('Overspender (>105%)', 0) / tot:.0%} spend over 105%."))

    # --- year
    yr = tests.get("One-way ANOVA: expenditure across years of study")
    if yr:
        y = df.dropna(subset=["year"]).groupby("year")["expenditure"].mean()
        ins.append(("Spending grows with year of study",
                    f"Average expenditure rises from Rs {y.iloc[0]:,.0f} in year {int(y.index[0])} to "
                    f"Rs {y.iloc[-1]:,.0f} in year {int(y.index[-1])} (ANOVA {pval(yr['p_value'])}). "
                    "Allowance also rises with year, so this is likely linked to allowance rather than "
                    "year itself."))

    # --- no difference results
    nd = []
    for k, label in [("Independent t-test: Male vs Female expenditure", "gender"),
                     ("One-way ANOVA: expenditure across course groups", "course")]:
        t = tests.get(k)
        if t and t["decision"] == "Fail to reject H0":
            nd.append(f"{label} ({pval(t['p_value'])})")
    if nd:
        ins.append(("No detectable difference",
                    "No statistically significant expenditure difference was found by " + " or ".join(nd) +
                    ". With these small groups, that is absence of evidence, not proof of equality."))

    # --- campus
    cp = tests.get("Independent t-test: Bidholi vs Kandoli expenditure")
    if cp:
        cm = df.dropna(subset=["campus"]).groupby("campus")["expenditure"].agg(["mean", "size"])
        hi_c, lo_c = cm["mean"].idxmax(), cm["mean"].idxmin()
        agree = (cp["decision"] == cp["robust_decision"])
        ins.append(("Campus " + ("(difference found)" if agree and cp["decision"] == "Reject H0" else "(inconclusive)"),
                    f"{hi_c} students spend more on average (Rs {cm.loc[hi_c, 'mean']:,.0f} vs "
                    f"Rs {cm.loc[lo_c, 'mean']:,.0f} at {lo_c}), but the smaller campus has only "
                    f"{int(cm['size'].min())} students. Welch t-test {pval(cp['p_value'])}, Mann-Whitney "
                    f"{pval(cp['robust_p_value'])}" +
                    ("; the two tests agree." if agree else "; the tests disagree about significance, so treat this as unconfirmed.")))

    # --- clusters
    cl = ml["clustering"]
    parts = [f"{p['students']} students: {p['label']} (avg allowance Rs {p['mean_allowance']:,.0f}, "
             f"spend Rs {p['mean_expenditure']:,.0f})" for p in cl["profiles"]]
    ins.append(("Behaviour clusters",
                f"K-Means (k = {cl['best_k']}, silhouette = {cl['silhouette']:.2f}) found: " + "; ".join(parts) +
                ". The small over-budget group spends far more than its allowance - worth checking whether "
                "these students have other funding sources (e.g. parents paying rent directly) or entry errors."))

    # --- model
    mc = pd.DataFrame(ml["model_comparison"]).set_index("model")
    base, rf = mc.loc["Baseline (mean)"], mc.loc[ml["best_model"]]
    top = ml["top_overall_model"]
    t_txt = ""
    if top != ml["best_model"]:
        t_txt = (f" A simple {top} model performs about as well (RMSE Rs {mc.loc[top, 'RMSE']:,.0f}), which means "
                 "the extra variables add little beyond allowance.")
    ins.append(("Predicting expenditure",
                f"The deployed {ml['best_model']} predicts expenditure with a cross-validated MAE of "
                f"Rs {rf['MAE']:,.0f} and R-squared of {rf['R2']:.2f}, versus MAE Rs {base['MAE']:,.0f} for "
                f"always guessing the mean.{t_txt} Treat it as an exploratory estimate, not a reliable predictor."))

    # --- data quality
    ins.append(("Data quality",
                f"{log['records_in']} records were reduced to {log['records_after_dedup']} after removing "
                f"{log['duplicates_removed']} exact duplicates; 1 extreme expenditure outlier "
                f"({log['expenditure_outliers'][0]['student_id']}: Rs {log['expenditure_outliers'][0]['expenditure']:,.0f} "
                f"vs allowance Rs {log['expenditure_outliers'][0]['allowance']:,.0f}) was excluded from modelling. "
                f"Missing values remain in gender ({log['missing_after_step2'].get('gender', 0)}), "
                f"allowance ({log['missing_after_step2'].get('allowance', 0)}) and "
                f"expenditure ({log['missing_after_step2'].get('expenditure', 0)})."))

    recs = [
        "Confirm whether allowance and expenditure are monthly or per-semester before publishing any figures.",
        "Collect more responses (especially Kandoli, Home and PG students) - groups under 10 limit statistical power.",
        "Add a question on other funding sources (rent paid by parents, scholarships) to explain over-budget students.",
        "Record gender and allowance for every respondent; they have the most missing values.",
    ]

    md = ["# CampusPulse - Key Insights\n"]
    for i, (t, x) in enumerate(ins, 1):
        md.append(f"**{i}. {t}.** {x}\n")
    md.append("## Recommendations\n")
    md += [f"- {r}" for r in recs]
    md.append("\n_All findings describe this sample only; sample sizes are small and results are exploratory._")
    (RES / "insights.md").write_text("\n".join(md), encoding="utf-8")
    save_json({"insights": [{"title": t, "text": x} for t, x in ins], "recommendations": recs}, "insights.json")
    print("\n".join(md))


if __name__ == "__main__":
    main()
