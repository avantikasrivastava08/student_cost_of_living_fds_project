"""
CampusPulse - Step 5: Machine learning (Units IV and V).

A. Least squares (normal equation) vs gradient descent for simple linear regression.
B. Supervised models predicting expenditure: Linear Regression, Decision Tree, Random Forest, KNN
   (+ mean-only baseline), evaluated by repeated 5-fold cross-validation (MAE, MSE, RMSE, R2).
C. K-Means clustering of financial behaviour (elbow + silhouette) with PCA visualisation.

Because only ~70 usable records exist, results are EXPLORATORY.
Outputs: outputs/results/*.csv|json, outputs/figures/ml_*.png, outputs/models/*.joblib
"""
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, silhouette_score)
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from common import FIG, MODELS, RES, SEED, ensure_dirs, load_analysis, modelling_rows, save_json

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

NUMERIC = ["allowance", "age", "year"]
CATEGORICAL = ["gender", "stay_group", "campus", "course_group", "locality"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "expenditure"


# ======================= A. Least squares vs gradient descent =======================
def gradient_descent_demo(df):
    s = df.dropna(subset=["allowance", TARGET])
    x = s["allowance"].values.astype(float)
    y = s[TARGET].values.astype(float)
    xs = (x - x.mean()) / x.std()
    ys = (y - y.mean()) / y.std()
    n = len(xs)

    # closed-form least squares (normal equation) on standardised data
    X = np.c_[np.ones(n), xs]
    theta_ls = np.linalg.solve(X.T @ X, X.T @ ys)

    # batch gradient descent on the same MSE loss
    theta = np.zeros(2)
    lr, epochs = 0.1, 200
    losses = []
    for _ in range(epochs):
        grad = (2 / n) * X.T @ (X @ theta - ys)
        theta -= lr * grad
        losses.append(float(np.mean((X @ theta - ys) ** 2)))

    # convert back to original units: y = b0 + b1 * x
    def to_raw(t):
        b1 = t[1] * y.std() / x.std()
        b0 = y.mean() + t[0] * y.std() - b1 * x.mean()
        return b0, b1

    b0_ls, b1_ls = to_raw(theta_ls)
    b0_gd, b1_gd = to_raw(theta)
    out = dict(n=n, learning_rate=lr, epochs=epochs,
               least_squares=dict(intercept=b0_ls, slope=b1_ls),
               gradient_descent=dict(intercept=b0_gd, slope=b1_gd),
               final_loss=losses[-1], loss_at_optimum=float(np.mean((X @ theta_ls - ys) ** 2)))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(losses, color="#d62728")
    axes[0].axhline(out["loss_at_optimum"], color="black", ls="--", label="Least-squares optimum")
    axes[0].set(title="Gradient Descent: MSE Loss per Epoch", xlabel="Epoch", ylabel="MSE (standardised)")
    axes[0].legend()
    axes[1].scatter(x, y, alpha=.6, label="Students")
    grid = np.linspace(x.min(), x.max(), 100)
    axes[1].plot(grid, b0_ls + b1_ls * grid, "k-", lw=2, label="Least squares")
    axes[1].plot(grid, b0_gd + b1_gd * grid, "r--", lw=2, label="Gradient descent")
    axes[1].set(title="Both Methods Find the Same Line", xlabel="Allowance (Rs)", ylabel="Expenditure (Rs)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "ml_01_gradient_descent.png", dpi=150)
    plt.close(fig)
    return out


# ======================= B. Supervised models =======================
def make_preprocessor(num_cols=None, cat_cols=None):
    num_cols = NUMERIC if num_cols is None else num_cols
    cat_cols = CATEGORICAL if cat_cols is None else cat_cols
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    parts = [("num", num, num_cols)]
    if cat_cols:
        parts.append(("cat", cat, cat_cols))
    return ColumnTransformer(parts)


def build_models():
    """name -> (estimator, numeric columns, categorical columns).
    The 'allowance only' model shows how much the extra features really add."""
    return {
        "Baseline (mean)": (DummyRegressor(strategy="mean"), NUMERIC, CATEGORICAL),
        "Linear Regression (allowance only)": (LinearRegression(), ["allowance"], []),
        "Linear Regression (all features)": (LinearRegression(), NUMERIC, CATEGORICAL),
        "Ridge Regression (all features)": (Ridge(alpha=10.0), NUMERIC, CATEGORICAL),
        "Decision Tree": (DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=SEED),
                          NUMERIC, CATEGORICAL),
        "Random Forest": (RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=3,
                                                random_state=SEED, n_jobs=-1), NUMERIC, CATEGORICAL),
        "KNN (k=5)": (KNeighborsRegressor(n_neighbors=5, weights="distance"), NUMERIC, CATEGORICAL),
    }


def make_pipe(est, num_cols, cat_cols):
    return Pipeline([("prep", make_preprocessor(num_cols, cat_cols)), ("model", clone(est))])


def evaluate_models(m):
    X, y = m[FEATURES], m[TARGET].values
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    rows, fitted = [], {}
    for name, (est, nc, cc) in build_models().items():
        fold = []
        for tr, te in cv.split(X):
            pipe = make_pipe(est, nc, cc).fit(X.iloc[tr], y[tr])
            p = pipe.predict(X.iloc[te])
            mse = mean_squared_error(y[te], p)
            fold.append((mean_absolute_error(y[te], p), mse, np.sqrt(mse), r2_score(y[te], p)))
        f = np.array(fold)
        rows.append(dict(model=name, MAE=f[:, 0].mean(), MSE=f[:, 1].mean(), RMSE=f[:, 2].mean(),
                         R2=f[:, 3].mean(), R2_std=f[:, 3].std(), MAE_std=f[:, 0].std()))
        fitted[name] = make_pipe(est, nc, cc).fit(X, y)
    res = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return res, fitted


def supervised(df):
    m = modelling_rows(df)
    res, fitted = evaluate_models(m)
    res.round(3).to_csv(RES / "model_comparison.csv", index=False)

    # The dashboard's prediction form asks for stay type, year, etc., so the deployed model must
    # actually use those inputs. The allowance-only model is reported, but not deployed.
    top_overall = res.iloc[0]["model"]
    candidates = res[~res["model"].isin(["Baseline (mean)", "Linear Regression (allowance only)"])]
    best_name = candidates.iloc[0]["model"]
    best = fitted[best_name]
    X, y = m[FEATURES], m[TARGET].values

    # out-of-fold predictions for the best model (each prediction made by a model that never saw that row)
    _, nc_b, cc_b = build_models()[best_name]
    oof = cross_val_predict(clone(best), X, y, cv=KFold(5, shuffle=True, random_state=SEED))
    pred_df = m[["student_id"]].copy()
    pred_df["actual"], pred_df["predicted"] = y, oof
    pred_df["error"] = pred_df["predicted"] - pred_df["actual"]
    pred_df.round(1).to_csv(RES / "predictions_cv.csv", index=False)

    # figures
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y, oof, alpha=.7, color="#3b6ea5")
    lim = [0, max(y.max(), oof.max()) * 1.05]
    ax.plot(lim, lim, "r--", label="Perfect prediction")
    ax.set(title=f"Predicted vs Actual Expenditure\n({best_name}, cross-validated)",
           xlabel="Actual (Rs)", ylabel="Predicted (Rs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "ml_02_predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    plot = res.melt(id_vars="model", value_vars=["MAE", "RMSE"], var_name="metric", value_name="Rs")
    sns.barplot(data=plot, x="model", y="Rs", hue="metric", palette=["#3b6ea5", "#e07b39"], ax=ax)
    ax.set(title="Model Comparison (5x5 repeated CV, lower is better)", xlabel="", ylabel="Error (Rs)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_ylim(0, plot["Rs"].max() * 1.2)
    ax.legend(loc="upper left", ncol=2, title=None)
    fig.tight_layout()
    fig.savefig(FIG / "ml_03_model_comparison.png", dpi=150)
    plt.close(fig)

    # random-forest feature importance (always computed for interpretation)
    rf = fitted["Random Forest"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names],
                        "importance": rf.named_steps["model"].feature_importances_})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    imp.round(4).to_csv(RES / "rf_feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    top = imp.head(10).iloc[::-1]
    ax.barh(top["feature"], top["importance"], color="#2a9d8f")
    ax.set(title="Random Forest Feature Importance (top 10)", xlabel="Importance")
    fig.tight_layout()
    fig.savefig(FIG / "ml_04_feature_importance.png", dpi=150)
    plt.close(fig)

    # linear regression coefficients (original-unit interpretation of the scaled numeric terms)
    lin = fitted["Linear Regression (all features)"]
    coefs = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in lin.named_steps["prep"].get_feature_names_out()],
                          "coefficient": lin.named_steps["model"].coef_})
    coefs.sort_values("coefficient", key=abs, ascending=False).round(1).to_csv(
        RES / "linear_regression_coefficients.csv", index=False)

    # persist the chosen model + metadata for the dashboard
    cats = {c: sorted(m[c].dropna().unique().tolist()) for c in CATEGORICAL}
    joblib.dump(dict(model=best, name=best_name, features=FEATURES, used_numeric=nc_b, used_categorical=cc_b, categories=cats,
                     numeric_defaults={c: float(m[c].median()) for c in NUMERIC},
                     cv_metrics=res[res["model"] == best_name].iloc[0].to_dict(), n_train=int(len(m))),
                MODELS / "best_model.joblib")
    res.attrs['top_overall'] = top_overall
    return res, best_name, imp


# ======================= C. Clustering =======================
def clustering(df):
    c = modelling_rows(df).dropna(subset=["allowance", "expenditure", "spending_ratio"]).copy()
    feats = ["allowance", "expenditure", "spending_ratio"]
    Xs = StandardScaler().fit_transform(c[feats])

    ks = list(range(2, 7))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xs)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Xs, km.labels_))
    best_k = ks[int(np.argmax(sil))]
    pd.DataFrame({"k": ks, "inertia": inertia, "silhouette": sil}).round(4).to_csv(
        RES / "kmeans_selection.csv", index=False)

    km = KMeans(n_clusters=best_k, n_init=20, random_state=SEED).fit(Xs)
    c["cluster_id"] = km.labels_

    # profile and label clusters
    prof = c.groupby("cluster_id").agg(
        students=("student_id", "size"), mean_allowance=("allowance", "mean"),
        mean_expenditure=("expenditure", "mean"), mean_spending_ratio=("spending_ratio", "mean"),
        mean_balance=("balance", "mean"), mean_year=("year", "mean"),
        top_stay=("stay_group", lambda s: s.mode().iloc[0] if s.notna().any() else "n/a")).reset_index()
    med_exp = c["expenditure"].median()

    def label(r):
        level = "High-spend" if r["mean_expenditure"] > med_exp * 1.25 else (
            "Low-spend" if r["mean_expenditure"] < med_exp * 0.75 else "Mid-spend")
        beh = "over-budget" if r["mean_spending_ratio"] > 1.15 else (
            "saver" if r["mean_spending_ratio"] < 0.85 else "balanced")
        return f"{level}, {beh}"

    prof["label"] = prof.apply(label, axis=1)
    prof.round(2).to_csv(RES / "cluster_profiles.csv", index=False)
    c["cluster_label"] = c["cluster_id"].map(prof.set_index("cluster_id")["label"])
    c[["student_id", "cluster_id", "cluster_label"] + feats + ["stay_group", "campus", "year"]].round(3).to_csv(
        RES / "cluster_assignments.csv", index=False)

    # PCA for 2D visualisation
    pca = PCA(n_components=2, random_state=SEED).fit(Xs)
    P = pca.transform(Xs)
    c["pc1"], c["pc2"] = P[:, 0], P[:, 1]
    c[["student_id", "pc1", "pc2", "cluster_id", "cluster_label"]].round(4).to_csv(RES / "cluster_pca.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    axes[0].plot(ks, inertia, "o-")
    axes[0].set(title="Elbow Method", xlabel="k", ylabel="Inertia")
    axes[1].plot(ks, sil, "o-", color="green")
    axes[1].axvline(best_k, color="red", ls="--", label=f"best k = {best_k}")
    axes[1].set(title="Silhouette Score", xlabel="k", ylabel="Silhouette")
    axes[1].legend()
    sns.scatterplot(data=c, x="pc1", y="pc2", hue="cluster_label", palette="Set1", s=70, ax=axes[2])
    axes[2].set(title=f"K-Means Clusters in PCA space (explained var. "
                      f"{pca.explained_variance_ratio_.sum():.0%})", xlabel="PC1", ylabel="PC2")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ml_05_clustering.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(data=c, x="allowance", y="expenditure", hue="cluster_label", palette="Set1", s=80, ax=ax)
    ax.set(title="Student Financial Behaviour Clusters", xlabel="Allowance (Rs)", ylabel="Expenditure (Rs)")
    lim = [0, max(c["allowance"].max(), c["expenditure"].max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ml_06_cluster_scatter.png", dpi=150)
    plt.close(fig)

    info = dict(best_k=best_k, silhouette=float(max(sil)), silhouette_by_k=dict(zip(map(str, ks), sil)),
                pca_explained_variance=pca.explained_variance_ratio_.tolist(), n=int(len(c)),
                profiles=prof.round(2).to_dict("records"))
    return info


def main():
    ensure_dirs()
    df = load_analysis()
    gd = gradient_descent_demo(modelling_rows(df))
    print("Least squares :", gd["least_squares"])
    print("Gradient desc.:", gd["gradient_descent"])

    res, best_name, imp = supervised(df)
    pd.set_option("display.width", 200)
    print("\nModel comparison (5x5 repeated CV):\n", res.round(3).to_string(index=False))
    print("\nDeployed model (best using all inputs):", best_name, "| best overall:", res.attrs.get("top_overall"))
    print("\nTop RF features:\n", imp.head(6).round(3).to_string(index=False))

    cl = clustering(df)
    print("\nBest k:", cl["best_k"], "silhouette: %.3f" % cl["silhouette"])
    print(pd.DataFrame(cl["profiles"]).to_string(index=False))

    save_json(dict(gradient_descent=gd, model_comparison=res.round(4).to_dict("records"),
                   best_model=best_name, top_overall_model=res.attrs.get("top_overall"), rf_importance=imp.head(10).round(4).to_dict("records"),
                   clustering=cl), "ml_summary.json")


if __name__ == "__main__":
    main()
