"""
CampusPulse - Step 4: Statistical analysis (Unit II).

Descriptive statistics, probability calculations, confidence intervals, one- and
two-tailed hypothesis tests, t-tests, ANOVA, correlation and chi-square tests.
Uses SciPy only. Every inferential result also has a non-parametric cross-check
because n is small and expenditure is not normally distributed.

Outputs: outputs/results/stats_results.csv, descriptive_stats.csv,
         confidence_intervals.csv, tukey_posthoc.csv, stats_summary.json, stats_report.md
"""
import itertools
import numpy as np
import pandas as pd
from scipy import stats

from common import ALPHA, SEED, RES, ensure_dirs, load_analysis, modelling_rows, save_json

MIN_GROUP_N = 5          # groups smaller than this are excluded from ANOVA / pairwise tests
rng = np.random.default_rng(SEED)
results = []             # one row per hypothesis test


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def verdict(p):
    return "Reject H0" if p < ALPHA else "Fail to reject H0"


def add(test, h0, h1, tail, stat_name, stat, p, effect_name, effect, n, robust_name, robust_p, note=""):
    results.append(dict(test=test, H0=h0, H1=h1, tails=tail, statistic_name=stat_name,
                        statistic=stat, p_value=p, decision=verdict(p), effect_size_name=effect_name,
                        effect_size=effect, n=n, robust_check=robust_name, robust_p_value=robust_p,
                        robust_decision=verdict(robust_p) if robust_p == robust_p else "",
                        note=note))


def mean_ci(x, conf=0.95):
    x = np.asarray(x, float)
    n = len(x)
    m, se = x.mean(), stats.sem(x)
    lo, hi = stats.t.interval(conf, n - 1, loc=m, scale=se)
    boots = [rng.choice(x, n, replace=True).mean() for _ in range(5000)]
    blo, bhi = np.percentile(boots, [(1 - conf) / 2 * 100, (1 + conf) / 2 * 100])
    return dict(n=n, mean=m, std=x.std(ddof=1), sem=se, t_ci_low=lo, t_ci_high=hi,
                boot_ci_low=blo, boot_ci_high=bhi)


def main():
    ensure_dirs()
    full = load_analysis()
    df = modelling_rows(full)
    summary = {"n_total": int(len(full)), "n_used": int(len(df)),
               "n_excluded_outlier": int(full["expenditure_outlier"].sum())}

    # ---------------- 1. Descriptive statistics ----------------
    desc_rows = []
    for col in ["allowance", "expenditure", "spending_ratio", "balance"]:
        x = df[col].dropna()
        mode = x.mode()
        sw_stat, sw_p = stats.shapiro(x)
        desc_rows.append(dict(variable=col, n=len(x), mean=x.mean(), median=x.median(),
                              mode=mode.iloc[0] if len(mode) else np.nan, variance=x.var(ddof=1),
                              std=x.std(ddof=1), min=x.min(), max=x.max(), skewness=stats.skew(x),
                              kurtosis=stats.kurtosis(x), shapiro_W=sw_stat, shapiro_p=sw_p,
                              normal_at_5pct=bool(sw_p >= ALPHA)))
    desc = pd.DataFrame(desc_rows)
    desc.to_csv(RES / "descriptive_stats.csv", index=False)

    # ---------------- 2. Confidence intervals ----------------
    ci_rows = []
    for col in ["expenditure", "allowance", "spending_ratio"]:
        ci_rows.append(dict(group=f"All students - {col}", **mean_ci(df[col].dropna())))
    for g, sub in df.dropna(subset=["stay_group"]).groupby("stay_group"):
        if len(sub) >= 3:
            ci_rows.append(dict(group=f"{g} - expenditure", **mean_ci(sub["expenditure"].dropna())))
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(RES / "confidence_intervals.csv", index=False)
    e_ci = ci.iloc[0]
    summary["expenditure_mean"] = e_ci["mean"]
    summary["expenditure_ci95"] = [e_ci["t_ci_low"], e_ci["t_ci_high"]]

    # ---------------- 3. Probability calculations ----------------
    exp = df["expenditure"].dropna()
    pair = df.dropna(subset=["allowance", "expenditure"])
    mu, sd = exp.mean(), exp.std(ddof=1)
    probs = {
        "P(expenditure > allowance) - empirical": float((pair["expenditure"] > pair["allowance"]).mean()),
        "P(expenditure > 10000) - empirical": float((exp > 10000).mean()),
        "P(expenditure > 10000) - Normal model": float(1 - stats.norm.cdf(10000, mu, sd)),
        "P(5000 <= expenditure <= 10000) - empirical": float(((exp >= 5000) & (exp <= 10000)).mean()),
        "P(5000 <= expenditure <= 10000) - Normal model": float(stats.norm.cdf(10000, mu, sd) - stats.norm.cdf(5000, mu, sd)),
        "Standard error of the mean (sampling distribution)": float(stats.sem(exp)),
    }
    summary["probabilities"] = probs

    # ---------------- 4. Hypothesis tests ----------------
    # H1: one-tailed paired t-test - do students spend MORE than their allowance on average?
    t, p = stats.ttest_rel(pair["expenditure"], pair["allowance"], alternative="greater")
    w_p = stats.wilcoxon(pair["expenditure"] - pair["allowance"], alternative="greater").pvalue
    diff = pair["expenditure"] - pair["allowance"]
    add("Paired t-test (one-tailed): expenditure vs allowance",
        "mean(expenditure) <= mean(allowance)", "mean(expenditure) > mean(allowance)", "one",
        "t", t, p, "Cohen's d (paired)", diff.mean() / diff.std(ddof=1), len(pair),
        "Wilcoxon signed-rank (one-tailed)", w_p, f"mean difference = {diff.mean():,.0f} Rs")

    # H2: two-tailed one-sample t-test on spending ratio vs 1
    r = df["spending_ratio"].dropna()
    t, p = stats.ttest_1samp(r, 1.0)
    w_p = stats.wilcoxon(r - 1.0).pvalue
    add("One-sample t-test (two-tailed): spending ratio vs 1",
        "mean spending ratio = 1", "mean spending ratio != 1", "two", "t", t, p,
        "Cohen's d", (r.mean() - 1) / r.std(ddof=1), len(r), "Wilcoxon signed-rank", w_p,
        f"mean ratio = {r.mean():.2f}")

    # H3: Welch two-sample t-tests (two-tailed)
    def welch(col, grp, a, b, label):
        s = df.dropna(subset=[col, grp])
        xa = s.loc[s[grp] == a, col]
        xb = s.loc[s[grp] == b, col]
        if len(xa) < 2 or len(xb) < 2:
            return
        t, p = stats.ttest_ind(xa, xb, equal_var=False)
        mw = stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue
        add(label, f"mean {col}({a}) = mean {col}({b})", f"mean {col}({a}) != mean {col}({b})", "two",
            "Welch t", t, p, "Cohen's d", cohens_d(xa, xb), f"{a}={len(xa)}, {b}={len(xb)}",
            "Mann-Whitney U", mw, f"{a} mean = {xa.mean():,.2f}; {b} mean = {xb.mean():,.2f}")

    welch("expenditure", "stay_group", "Hostel", "Flat", "Independent t-test: Hostel vs Flat expenditure")
    welch("expenditure", "stay_group", "Hostel", "PG", "Independent t-test: Hostel vs PG expenditure")
    welch("expenditure", "gender", "Male", "Female", "Independent t-test: Male vs Female expenditure")
    welch("expenditure", "campus", "Bidholi", "Kandoli", "Independent t-test: Bidholi vs Kandoli expenditure")
    welch("spending_ratio", "stay_group", "Hostel", "Flat", "Independent t-test: Hostel vs Flat spending ratio")

    # H4: one-way ANOVA (+ Kruskal-Wallis) across groups with n >= MIN_GROUP_N
    def anova(col, grp, label, data=None):
        s = (df if data is None else data).dropna(subset=[col, grp])
        sizes = s[grp].value_counts()
        keep = sizes[sizes >= MIN_GROUP_N].index.tolist()
        s = s[s[grp].isin(keep)]
        groups = [g[col].values for _, g in s.groupby(grp)]
        if len(groups) < 2:
            return None
        F, p = stats.f_oneway(*groups)
        H, kp = stats.kruskal(*groups)
        grand = s[col].mean()
        ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
        sst = ((s[col] - grand) ** 2).sum()
        excluded = sorted(set(sizes.index) - set(keep))
        note = "groups: " + ", ".join(f"{k}(n={sizes[k]})" for k in sorted(keep))
        if excluded:
            note += f"; excluded (n<{MIN_GROUP_N}): {', '.join(excluded)}"
        add(label, f"all {grp} group means are equal", f"at least one {grp} mean differs", "two",
            "F", F, p, "eta squared", ssb / sst, int(len(s)), "Kruskal-Wallis", kp, note)
        return s, keep

    out = anova("expenditure", "stay_group", "One-way ANOVA: expenditure across accommodation types")
    anova("expenditure", "course_group", "One-way ANOVA: expenditure across course groups")
    s_year = df.dropna(subset=["year"]).copy()
    s_year["year_label"] = "Year " + s_year["year"].astype(int).astype(str)
    anova("expenditure", "year_label", "One-way ANOVA: expenditure across years of study", data=s_year)

    # Tukey HSD post-hoc for accommodation groups
    tukey_rows = []
    if out is not None:
        s, keep = out
        arrays = [s.loc[s["stay_group"] == k, "expenditure"].values for k in sorted(keep)]
        th = stats.tukey_hsd(*arrays)
        names = sorted(keep)
        for i, j in itertools.combinations(range(len(names)), 2):
            tukey_rows.append(dict(group_a=names[i], group_b=names[j],
                                   mean_diff=arrays[i].mean() - arrays[j].mean(),
                                   p_value=th.pvalue[i, j], significant=bool(th.pvalue[i, j] < ALPHA)))
    pd.DataFrame(tukey_rows).to_csv(RES / "tukey_posthoc.csv", index=False)

    # ---------------- 5. Correlation ----------------
    corr_rows = []
    for a, b in [("allowance", "expenditure"), ("age", "expenditure"), ("year", "expenditure"),
                 ("allowance", "spending_ratio")]:
        s = df.dropna(subset=[a, b])
        pr, pp = stats.pearsonr(s[a], s[b])
        sr, sp_ = stats.spearmanr(s[a], s[b])
        corr_rows.append(dict(pair=f"{a} vs {b}", n=len(s), pearson_r=pr, pearson_p=pp,
                              spearman_rho=sr, spearman_p=sp_, r_squared=pr ** 2))
        add(f"Pearson correlation: {a} vs {b}", "rho = 0", "rho != 0", "two", "r", pr, pp,
            "r squared", pr ** 2, len(s), "Spearman", sp_, f"Pearson r = {pr:.2f}; Spearman rho = {sr:.2f}")
    pd.DataFrame(corr_rows).to_csv(RES / "correlations.csv", index=False)

    # ---------------- 6. Chi-square tests of independence ----------------
    def chi(a, b, label):
        s = df.dropna(subset=[a, b])
        tab = pd.crosstab(s[a], s[b])
        if tab.shape[0] < 2 or tab.shape[1] < 2:
            return
        c2, p, dof, exp_ = stats.chi2_contingency(tab)
        v = np.sqrt(c2 / (tab.values.sum() * (min(tab.shape) - 1)))
        low = (exp_ < 5).mean() * 100
        fisher_p = stats.fisher_exact(tab.values)[1] if tab.shape == (2, 2) else np.nan
        note = f"{low:.0f}% of cells have expected count < 5" + (" (result unreliable)" if low > 20 else "")
        add(label, f"{a} and {b} are independent", f"{a} and {b} are associated", "two", "chi-square",
            c2, p, "Cramer's V", v, int(tab.values.sum()),
            "Fisher exact (2x2 only)" if fisher_p == fisher_p else "", fisher_p, note)

    chi("stay_group", "gender", "Chi-square: accommodation vs gender")
    chi("stay_group", "campus", "Chi-square: accommodation vs campus")
    chi("course_group", "stay_group", "Chi-square: course vs accommodation")
    chi("gender", "spending_category", "Chi-square: gender vs spending behaviour")

    # ---------------- Save ----------------
    res = pd.DataFrame(results)
    res.to_csv(RES / "stats_results.csv", index=False)
    summary["tests"] = res[["test", "statistic", "p_value", "decision", "effect_size", "robust_p_value",
                            "robust_decision", "note"]].to_dict("records")
    summary["correlation_allowance_expenditure"] = corr_rows[0]
    summary["descriptive"] = desc.set_index("variable").to_dict("index")
    save_json(summary, "stats_summary.json")
    write_report(res, desc, ci, probs, summary)

    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(res[["test", "statistic", "p_value", "decision", "robust_p_value"]].round(4).to_string(index=False))
    lo, hi = summary["expenditure_ci95"]
    print(f"\n95% CI for mean expenditure: {lo:,.0f} - {hi:,.0f}")


def write_report(res, desc, ci, probs, summary):
    L = []
    L.append("# CampusPulse - Statistical Analysis Report\n")
    L.append(f"Sample: {summary['n_used']} students with valid expenditure "
             f"({summary['n_total']} unique records; {summary['n_excluded_outlier']} extreme outlier excluded). "
             f"Significance level alpha = {ALPHA}.\n")
    L.append("## 1. Descriptive statistics\n")
    L.append(desc[["variable", "n", "mean", "median", "mode", "std", "skewness", "shapiro_p", "normal_at_5pct"]]
             .round(3).to_markdown(index=False) if _has_tabulate() else desc.round(3).to_string(index=False))
    L.append("\nShapiro-Wilk p-values below 0.05 mean the variable is not normally distributed, "
             "so each parametric test below is paired with a non-parametric cross-check.\n")
    L.append("## 2. Confidence intervals (95%)\n")
    c = ci.iloc[0]
    L.append(f"The mean monthly expenditure is Rs {c['mean']:,.0f}; the 95% t-interval is "
             f"Rs {c['t_ci_low']:,.0f} to Rs {c['t_ci_high']:,.0f} (bootstrap: Rs {c['boot_ci_low']:,.0f} to "
             f"Rs {c['boot_ci_high']:,.0f}).\n")
    L.append("## 3. Probability calculations\n")
    for k, v in probs.items():
        L.append(f"- {k}: {v:.3f}")
    L.append("\n## 4. Hypothesis tests\n")
    for _, r in res.iterrows():
        agree = ""
        if r["robust_decision"]:
            agree = ("Non-parametric check agrees." if r["robust_decision"] == r["decision"]
                     else "**Non-parametric check disagrees - interpret with caution.**")
        L.append(f"**{r['test']}**  \nH0: {r['H0']}; H1: {r['H1']} ({r['tails']}-tailed).  \n"
                 f"{r['statistic_name']} = {r['statistic']:.3f}, p = {r['p_value']:.4f} -> **{r['decision']}** "
                 f"at 5%. Effect size ({r['effect_size_name']}) = {r['effect_size']:.2f}. "
                 f"{r['robust_check']} p = {r['robust_p_value']:.4f}. {agree}  \n_{r['note']}_\n")
    L.append("## 5. Caveats\n")
    L.append("- Small samples (several groups have n < 10) give low power; non-significant results do not prove "
             "that groups are equal.\n- Many tests were run; with alpha = 0.05 about 1 in 20 true-null tests "
             "would appear significant by chance, so treat borderline p-values cautiously.\n"
             "- Results describe this sample of students, not the wider student population.\n"
             "- Check the reporting period (monthly vs semester) of allowance and expenditure before quoting figures.\n")
    (RES / "stats_report.md").write_text("\n".join(L), encoding="utf-8")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
