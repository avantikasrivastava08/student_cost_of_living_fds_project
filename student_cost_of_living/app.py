"""
CampusPulse - Interactive dashboard (Streamlit).

Run the pipeline once, then start the app:
    python run_all.py
    streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

from common import (ANALYSIS_FILE, CLEANED_FILE, FIG, FOLDER, MODELS, RES, load_analysis, load_json)

st.set_page_config(page_title="CampusPulse", page_icon="💸", layout="wide")

PAGES = ["Home", "Data Quality", "EDA", "Statistics", "Student Clusters", "ML Models",
         "Predict Expenditure", "Insights"]
GROUP_VARS = {"Accommodation": "stay_group", "Campus": "campus", "Gender": "gender",
              "Course": "course_group", "Year": "year", "Spending behaviour": "spending_category"}


# ----------------------------- data loading -----------------------------
@st.cache_data
def get_data():
    return load_analysis()


@st.cache_data
def get_csv(name):
    return pd.read_csv(RES / name)


@st.cache_data
def get_json(name):
    return load_json(name)


@st.cache_resource
def get_model():
    return joblib.load(MODELS / "best_model.joblib")


def read_text(name):
    return (RES / name).read_text(encoding="utf-8")


def download(label, df_or_text, filename, mime="text/csv"):
    data = df_or_text.to_csv(index=False).encode() if isinstance(df_or_text, pd.DataFrame) else df_or_text
    st.download_button(label, data, file_name=filename, mime=mime)


def money(x):
    return "n/a" if pd.isna(x) else f"Rs {x:,.0f}"


# ----------------------------- sidebar filters -----------------------------
def sidebar_filters(df):
    st.sidebar.markdown("### Filters (EDA & Statistics playground)")
    sel = {}
    for label, col in [("Campus", "campus"), ("Accommodation", "stay_group"),
                       ("Course", "course_group"), ("Gender", "gender")]:
        opts = sorted(df[col].dropna().unique().tolist())
        sel[col] = st.sidebar.multiselect(label, opts, default=opts)
    years = sorted(df["year"].dropna().unique().astype(int).tolist())
    sel["year"] = st.sidebar.multiselect("Year", years, default=years)
    include_outlier = st.sidebar.checkbox("Include extreme outlier", value=False)
    keep_unknown = st.sidebar.checkbox("Keep rows with unknown values in a filtered column", value=True)

    out = df.copy()
    if not include_outlier:
        out = out[~out["expenditure_outlier"]]
    for col, chosen in sel.items():
        mask = out[col].isin(chosen) if col != "year" else out[col].isin([float(c) for c in chosen])
        if keep_unknown:
            mask = mask | out[col].isna()
        out = out[mask]
    return out


# ----------------------------- pages -----------------------------
def page_home(df, filtered):
    st.title("💸 CampusPulse")
    st.caption("Student Financial Behaviour & Lifestyle Analytics System")
    use = df[df["expenditure"].notna() & ~df["expenditure_outlier"]]
    c = st.columns(5)
    c[0].metric("Unique records", len(df))
    c[1].metric("Usable for analysis", len(use))
    c[2].metric("Avg allowance", money(use["allowance"].mean()))
    c[3].metric("Avg expenditure", money(use["expenditure"].mean()))
    c[4].metric("Spend more than allowance", f"{use['overspender'].mean():.0%}")

    st.markdown("""
**Pipeline:** raw CSV -> cleaning (`data_cleaning_simple.py`) -> de-duplication, outlier flags & feature
engineering -> EDA -> statistical tests -> clustering -> expenditure prediction -> this dashboard.
Use the pages on the left to explore each stage.
""")
    st.subheader("Dataset preview")
    st.dataframe(df.drop(columns=["stay"]), width="stretch", height=300)
    download("Download analysis dataset (CSV)", df, "analysis_dataset.csv")
    st.info("Allowance and expenditure are assumed to cover the same period (e.g. monthly). "
            "Confirm the reporting period before quoting figures. Names were removed for privacy.")


def page_quality(df):
    st.title("Data Quality")
    log = get_json("preprocessing_log.json")
    c = st.columns(4)
    c[0].metric("Records in", log["records_in"])
    c[1].metric("Exact duplicates removed", log["duplicates_removed"])
    c[2].metric("Records kept", log["records_after_dedup"])
    c[3].metric("Extreme outliers flagged", len(log["expenditure_outliers"]))

    st.subheader("Missing values after cleaning")
    miss = df.drop(columns=["student_id"]).isna().sum().reset_index()
    miss.columns = ["column", "missing"]
    miss = miss[miss["missing"] > 0].sort_values("missing")
    st.plotly_chart(px.bar(miss, x="missing", y="column", orientation="h"), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Cleaning report (step 1)")
        if (FOLDER / "data_quality_report.csv").exists():
            st.dataframe(pd.read_csv(FOLDER / "data_quality_report.csv"), width="stretch")
    with right:
        st.subheader("Category consolidation (step 2)")
        t = pd.DataFrame({"column": list(log["unique_values_before"]),
                          "unique values before": list(log["unique_values_before"].values()),
                          "unique values after": [log["unique_values_after"].get(k, log["unique_values_after"].get(
                              "stay_detail" if k == "stay" else k)) for k in log["unique_values_before"]]})
        st.dataframe(t, width="stretch")

    st.subheader("Removed duplicates")
    st.write("Rows that were exact copies (all fields) of an earlier row: " + ", ".join(log["duplicate_ids_removed"]))
    st.subheader("Flagged values")
    st.write(f"Expenditure above the 3 x IQR fence (Rs {log['expenditure_iqr_fence_hi']:,.0f}): "
             + "; ".join(f"{o['student_id']} (allowance Rs {o['allowance']:,.0f}, expenditure Rs {o['expenditure']:,.0f})"
                         for o in log["expenditure_outliers"]))
    st.write("Zero allowance: " + (", ".join(log["allowance_zero_ids"]) or "none") +
             " | Zero expenditure: " + (", ".join(log["expenditure_zero_ids"]) or "none") +
             " (kept, but spending ratio is undefined when allowance is 0).")


def page_eda(filtered):
    st.title("Exploratory Data Analysis")
    st.caption(f"{len(filtered)} students match the current filters.")
    if filtered.empty:
        st.warning("No rows match the filters.")
        return
    t1, t2, t3, t4, t5 = st.tabs(["Distributions", "Compare groups", "Allowance vs Expenditure",
                                  "Correlation", "Summary tables"])
    with t1:
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(filtered, x="allowance", nbins=15, marginal="box",
                                    title="Allowance distribution"), width="stretch")
        b.plotly_chart(px.histogram(filtered, x="expenditure", nbins=15, marginal="box",
                                    title="Expenditure distribution"), width="stretch")
        ratio = filtered.dropna(subset=["spending_ratio"])
        st.plotly_chart(px.histogram(ratio, x="spending_ratio", nbins=20, marginal="box",
                                     title="Spending ratio (expenditure / allowance)"), width="stretch")
    with t2:
        label = st.selectbox("Group by", list(GROUP_VARS))
        metric = st.selectbox("Measure", ["expenditure", "allowance", "spending_ratio", "balance"])
        col = GROUP_VARS[label]
        d = filtered.dropna(subset=[col, metric]).copy()
        d[col] = d[col].astype(str)
        a, b = st.columns(2)
        a.plotly_chart(px.box(d, x=col, y=metric, points="all", title=f"{metric} by {label}"),
                       width="stretch")
        agg = d.groupby(col)[metric].agg(["mean", "median", "count"]).reset_index()
        b.plotly_chart(px.bar(agg, x=col, y="mean", text="count", title=f"Mean {metric} (labels = n)"),
                       width="stretch")
    with t3:
        s = filtered.dropna(subset=["allowance", "expenditure"])
        color = st.selectbox("Colour by", list(GROUP_VARS), index=0)
        s = s.assign(**{GROUP_VARS[color]: s[GROUP_VARS[color]].astype(str)})
        fig = px.scatter(s, x="allowance", y="expenditure", color=GROUP_VARS[color],
                         hover_data=["student_id", "spending_ratio"], title="Allowance vs expenditure")
        if len(s) >= 3:
            slope, intercept = np.polyfit(s["allowance"], s["expenditure"], 1)
            xs = np.array([0, s["allowance"].max()])
            fig.add_scatter(x=xs, y=intercept + slope * xs, mode="lines", name="Least-squares line",
                            line=dict(color="black"))
            fig.add_scatter(x=xs, y=xs, mode="lines", name="Spend = allowance",
                            line=dict(color="red", dash="dash"))
            r = s[["allowance", "expenditure"]].corr().iloc[0, 1]
            st.write(f"Pearson r = **{r:.2f}**; fitted line: expenditure = {intercept:,.0f} + {slope:.2f} x allowance")
        st.plotly_chart(fig, width="stretch")
    with t4:
        cols = ["allowance", "expenditure", "spending_ratio", "balance", "age", "year"]
        corr = filtered[cols].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Pearson correlation"), width="stretch")
    with t5:
        st.dataframe(filtered[["allowance", "expenditure", "spending_ratio", "balance", "age", "year"]]
                     .describe().round(2), width="stretch")
        st.dataframe(get_csv("eda_group_summary.csv"), width="stretch")
        download("Download filtered data", filtered, "filtered_data.csv")
    with st.expander("Static EDA figures from the pipeline (12 images)"):
        imgs = sorted(FIG.glob("0*.png")) + sorted(FIG.glob("1*.png"))
        for i in range(0, len(imgs), 2):
            cols = st.columns(2)
            for c, img in zip(cols, imgs[i:i + 2]):
                c.image(str(img), width="stretch")


def page_stats(filtered):
    st.title("Statistical Analysis")
    st.caption("Pipeline results use all usable records; the playground below uses your sidebar filters.")
    res = get_csv("stats_results.csv")
    t1, t2, t3, t4 = st.tabs(["Hypothesis tests", "Descriptives & CI", "Probability", "Try your own t-test"])
    with t1:
        show = res[["test", "tails", "statistic_name", "statistic", "p_value", "decision",
                    "effect_size_name", "effect_size", "robust_check", "robust_p_value", "n", "note"]].copy()
        st.dataframe(show.round(4), width="stretch", height=520)
        st.markdown("Decision uses alpha = 0.05. A parametric test paired with a non-parametric cross-check "
                    "is shown because n is small and expenditure is not normally distributed.")
        st.subheader("Tukey HSD post-hoc (accommodation types)")
        st.dataframe(get_csv("tukey_posthoc.csv").round(4), width="stretch")
    with t2:
        st.dataframe(get_csv("descriptive_stats.csv").round(3), width="stretch")
        ci = get_csv("confidence_intervals.csv")
        st.dataframe(ci.round(1), width="stretch")
        ci_plot = ci[ci["group"].str.contains("expenditure")].copy()
        fig = px.scatter(ci_plot, x="mean", y="group", error_x=ci_plot["t_ci_high"] - ci_plot["mean"],
                         error_x_minus=ci_plot["mean"] - ci_plot["t_ci_low"], title="Mean expenditure with 95% CI")
        st.plotly_chart(fig, width="stretch")
    with t3:
        probs = get_json("stats_summary.json")["probabilities"]
        st.dataframe(pd.DataFrame({"quantity": list(probs), "value": [round(v, 4) for v in probs.values()]}),
                     width="stretch")
    with t4:
        label = st.selectbox("Compare groups of", list(GROUP_VARS)[:5], key="tt_group")
        measure = st.selectbox("Measure", ["expenditure", "allowance", "spending_ratio"], key="tt_measure")
        col = GROUP_VARS[label]
        d = filtered.dropna(subset=[col, measure])
        levels = sorted(d[col].astype(str).unique())
        if len(levels) < 2:
            st.info("Need at least two groups in the filtered data.")
        else:
            a = st.selectbox("Group A", levels, index=0)
            b = st.selectbox("Group B", levels, index=1)
            xa = d.loc[d[col].astype(str) == a, measure]
            xb = d.loc[d[col].astype(str) == b, measure]
            if a == b or len(xa) < 2 or len(xb) < 2:
                st.info("Pick two different groups with at least 2 students each.")
            else:
                t, p = stats.ttest_ind(xa, xb, equal_var=False)
                mw = stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue
                st.write(f"**{a}** (n={len(xa)}, mean={xa.mean():,.2f}) vs **{b}** (n={len(xb)}, mean={xb.mean():,.2f})")
                st.write(f"Welch t = {t:.3f}, p = {p:.4f} | Mann-Whitney p = {mw:.4f} -> "
                         + ("significant at 5%" if p < 0.05 else "not significant at 5%"))
                if min(len(xa), len(xb)) < 10:
                    st.warning("Small group: low statistical power.")
    download("Download full statistical report (Markdown)", read_text("stats_report.md"),
             "stats_report.md", "text/markdown")


def page_clusters():
    st.title("Student Financial Behaviour Clusters")
    ml = get_json("ml_summary.json")["clustering"]
    prof = get_csv("cluster_profiles.csv")
    pca = get_csv("cluster_pca.csv")
    assign = get_csv("cluster_assignments.csv")
    sel = get_csv("kmeans_selection.csv")
    c = st.columns(3)
    c[0].metric("Clusters (best silhouette)", ml["best_k"])
    c[1].metric("Silhouette score", f"{ml['silhouette']:.2f}")
    c[2].metric("PCA variance explained", f"{sum(ml['pca_explained_variance']):.0%}")
    a, b = st.columns(2)
    a.plotly_chart(px.scatter(assign, x="allowance", y="expenditure", color="cluster_label",
                              hover_data=["student_id", "spending_ratio"], title="Clusters"), width="stretch")
    b.plotly_chart(px.scatter(pca, x="pc1", y="pc2", color="cluster_label", hover_data=["student_id"],
                              title="Clusters in PCA space"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.line(sel, x="k", y="inertia", markers=True, title="Elbow method"), width="stretch")
    b.plotly_chart(px.line(sel, x="k", y="silhouette", markers=True, title="Silhouette score"),
                   width="stretch")
    st.subheader("Cluster profiles")
    st.dataframe(prof, width="stretch")
    st.caption("Clusters use standardised allowance, expenditure and spending ratio. "
               "Exploratory only: small sample, and cluster labels are descriptive.")
    download("Download cluster assignments", assign, "cluster_assignments.csv")


def page_models():
    st.title("Expenditure Prediction Models")
    ml = get_json("ml_summary.json")
    comp = get_csv("model_comparison.csv")
    st.markdown(f"Deployed model: **{ml['best_model']}** (best model that uses all inputs). "
                f"Best overall: **{ml['top_overall_model']}**. Metrics are 5x5 repeated cross-validation.")
    st.dataframe(comp, width="stretch")
    a, b = st.columns(2)
    long = comp.melt(id_vars="model", value_vars=["MAE", "RMSE"], var_name="metric", value_name="Rs")
    a.plotly_chart(px.bar(long, x="model", y="Rs", color="metric", barmode="group",
                          title="Error by model (lower is better)"), width="stretch")
    pred = get_csv("predictions_cv.csv")
    fig = px.scatter(pred, x="actual", y="predicted", hover_data=["student_id"],
                     title="Predicted vs actual (cross-validated)")
    m = max(pred["actual"].max(), pred["predicted"].max())
    fig.add_scatter(x=[0, m], y=[0, m], mode="lines", name="Perfect", line=dict(color="red", dash="dash"))
    b.plotly_chart(fig, width="stretch")
    imp = get_csv("rf_feature_importance.csv").head(10).iloc[::-1]
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                           title="Random Forest feature importance"), width="stretch")
    gd = ml["gradient_descent"]
    st.subheader("Least squares vs gradient descent (allowance -> expenditure)")
    st.write(f"Least squares: expenditure = {gd['least_squares']['intercept']:,.1f} + "
             f"{gd['least_squares']['slope']:.4f} x allowance  \n"
             f"Gradient descent ({gd['epochs']} epochs, lr={gd['learning_rate']}): "
             f"{gd['gradient_descent']['intercept']:,.1f} + {gd['gradient_descent']['slope']:.4f} x allowance")
    img = FIG / "ml_01_gradient_descent.png"
    if img.exists():
        st.image(str(img), width="stretch")
    st.warning("Only ~70 usable records: models are exploratory. A model that uses allowance alone performs "
               "about as well as the full models, so extra variables add little.")


def page_predict():
    st.title("Predict Expenditure")
    bundle = get_model()
    cats = bundle["categories"]
    d = bundle["numeric_defaults"]
    c = st.columns(3)
    allowance = c[0].number_input("Monthly allowance (Rs)", 0, 50000, int(d["allowance"]), step=500)
    age = c[1].number_input("Age", 16, 40, int(d["age"]))
    year = c[2].selectbox("Year of study", [1, 2, 3, 4], index=int(d["year"]) - 1)
    c = st.columns(3)
    stay = c[0].selectbox("Accommodation", cats["stay_group"])
    campus = c[1].selectbox("Campus", cats["campus"])
    course = c[2].selectbox("Course", cats["course_group"])
    c = st.columns(2)
    gender = c[0].selectbox("Gender", cats["gender"])
    locality = c[1].selectbox("Locality", cats["locality"])
    X = pd.DataFrame([{"allowance": allowance, "age": age, "year": year, "gender": gender,
                       "stay_group": stay, "campus": campus, "course_group": course, "locality": locality}])
    pred = float(bundle["model"].predict(X[bundle["features"]])[0])
    mae = bundle["cv_metrics"]["MAE"]
    st.metric("Estimated expenditure", money(pred),
              delta=f"{pred - allowance:+,.0f} vs allowance", delta_color="off")
    st.write(f"Typical error of this model is about **{money(mae)}** (cross-validated MAE), so a reasonable range "
             f"is roughly **{money(max(pred - mae, 0))} to {money(pred + mae)}**.")
    if allowance > 18000 or allowance < 2000:
        st.warning("This allowance is at or outside the range of the training data; the estimate is unreliable.")
    st.caption(f"Model: {bundle['name']}, trained on {bundle['n_train']} students. Exploratory estimate only.")


def page_insights():
    st.title("Key Insights")
    data = get_json("insights.json")
    for i, item in enumerate(data["insights"], 1):
        st.markdown(f"**{i}. {item['title']}.** {item['text']}")
    st.subheader("Recommendations")
    for r in data["recommendations"]:
        st.markdown(f"- {r}")
    st.caption("All findings describe this sample only; sample sizes are small and results are exploratory.")
    a, b = st.columns(2)
    with a:
        download("Download insights (Markdown)", read_text("insights.md"), "insights.md", "text/markdown")
    with b:
        download("Download statistical report (Markdown)", read_text("stats_report.md"),
                 "stats_report.md", "text/markdown")


# ----------------------------- main -----------------------------
def main():
    if not ANALYSIS_FILE.exists() or not (RES / "insights.json").exists():
        st.error("Pipeline outputs not found. Run `python run_all.py` in this folder first, then reload.")
        st.stop()
    df = get_data()
    st.sidebar.title("CampusPulse")
    page = st.sidebar.radio("Go to", PAGES)
    filtered = sidebar_filters(df)
    if page == "Home":
        page_home(df, filtered)
    elif page == "Data Quality":
        page_quality(df)
    elif page == "EDA":
        page_eda(filtered)
    elif page == "Statistics":
        page_stats(filtered)
    elif page == "Student Clusters":
        page_clusters()
    elif page == "ML Models":
        page_models()
    elif page == "Predict Expenditure":
        page_predict()
    else:
        page_insights()


main()
