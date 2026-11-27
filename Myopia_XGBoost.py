from pathlib import Path
import math
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    import shap
except ImportError as exc:
    raise ImportError("Install SHAP first: pip install shap") from exc

FEATURE_FILE = Path("Myopia_features_all.xlsx")
AXIAL_LENGTH_FILE = Path("Myopia_raw axial length.xlsx")
OUTPUT_DIR = Path("myopia_xgboost_results")

FEATURES = [
    "IOPmax", "IOPini", "IOPrec", "Slopeinc", "Slopedec",
    "Asymmetry index", "AUC", "CL", "IOPchan", "SD", "CV",
    "AUCinc", "AUCdec", "IOPres", "AUCabove", "T_50_dec",
]
TARGET = "AL_change"
ANIMAL_COL = "Animal_ID"
WEEK_COL = "Week"

OUTER_SEED = 4321
SHAP_SEED = 2026
N_PERMUTATIONS = 100
N_INNER_FOLDS = 4
N_SHAP_FOLDS = 5
PERMUTED_RABBIT = "sub3"
N_SUBJECT_PERMUTATIONS = 1000

PARAM_GRID = {
    "n_estimators": [50, 100],
    "max_depth": [1, 2],
    "learning_rate": [0.03, 0.1],
    "reg_lambda": [1, 5],
}

FEATURE_LABELS = {
    "IOPmax": r"IOP$_{max}$", "IOPini": r"IOP$_0$",
    "IOPrec": r"IOP$_{rec}$", "Slopeinc": r"Slope$_{inc}$",
    "Slopedec": r"Slope$_{dec}$", "Asymmetry index": "AI",
    "AUC": "AUC", "CL": "CL", "IOPchan": r"IOP$_{chan}$",
    "SD": "SD", "CV": "CV", "AUCinc": r"AUC$_{inc}$",
    "AUCdec": r"AUC$_{dec}$", "IOPres": r"IOP$_{res}$",
    "AUCabove": r"AUC$_{above}$", "T_50_dec": r"T$_{50}$",
}

def load_dataset():
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Feature workbook not found: {FEATURE_FILE}")
    if not AXIAL_LENGTH_FILE.exists():
        raise FileNotFoundError(f"Axial-length workbook not found: {AXIAL_LENGTH_FILE}")

    al = pd.read_excel(AXIAL_LENGTH_FILE, sheet_name=0, header=1)
    week_col = next(
        (c for c in al.columns if str(c).strip().lower() == "weeks"), None
    )
    if week_col is None:
        raise ValueError(f"No 'Weeks' column in axial-length workbook: {al.columns.tolist()}")

    animal_cols = [c for c in al.columns if str(c).strip().isdigit()]
    if not animal_cols:
        raise ValueError("No numeric animal columns (e.g., 1–8) found in axial-length workbook.")

    al[week_col] = pd.to_numeric(al[week_col], errors="coerce").round(6)
    al_long = al.melt(
        id_vars=[week_col], value_vars=animal_cols,
        var_name="animal_number", value_name=TARGET,
    )
    al_long = al_long.rename(columns={week_col: WEEK_COL})
    al_long["animal_number"] = al_long["animal_number"].astype(str).str.strip()
    al_long[WEEK_COL] = pd.to_numeric(al_long[WEEK_COL], errors="coerce").round(6)
    al_long[TARGET] = pd.to_numeric(al_long[TARGET], errors="coerce")
    al_long = al_long.dropna(subset=[WEEK_COL, TARGET])

    xls = pd.ExcelFile(FEATURE_FILE)
    sheets = [s for s in xls.sheet_names if re.fullmatch(r"sub\d+", str(s).strip(), re.I)]
    if not sheets:
        raise ValueError(f"Expected sheets named sub1, sub2, ...; found {xls.sheet_names}")

    rows = []
    for sheet in sheets:
        match = re.search(r"(\d+)", str(sheet))
        animal_number = str(int(match.group(1)))
        feat = pd.read_excel(FEATURE_FILE, sheet_name=sheet, header=1)
        if feat.shape[1] < 3:
            raise ValueError(f"Unexpected column layout in sheet {sheet}.")
        time_col = feat.columns[1]
        missing = [f for f in FEATURES if f not in feat.columns]
        if missing:
            raise ValueError(f"Missing features in {sheet}: {missing}")

        feat = feat[[time_col] + FEATURES].copy().rename(columns={time_col: WEEK_COL})
        feat[WEEK_COL] = pd.to_numeric(feat[WEEK_COL], errors="coerce").round(6)
        for col in FEATURES:
            feat[col] = pd.to_numeric(feat[col], errors="coerce")
        feat = feat.dropna(subset=[WEEK_COL] + FEATURES)

        al_one = al_long.loc[
            al_long["animal_number"] == animal_number, [WEEK_COL, TARGET]
        ]
        if al_one.empty:
            raise ValueError(f"No axial-length data for {sheet} (animal {animal_number}).")

        merged = feat.merge(al_one, on=WEEK_COL, how="inner", validate="one_to_one")
        merged[ANIMAL_COL] = f"sub{animal_number}"
        rows.append(merged)

    data = pd.concat(rows, ignore_index=True)
    data = data.dropna(subset=FEATURES + [TARGET])
    data = data.sort_values([ANIMAL_COL, WEEK_COL]).reset_index(drop=True)
    if data[ANIMAL_COL].nunique() < 5:
        raise ValueError("At least five rabbits are needed for the requested grouped 5-fold SHAP analysis.")
    if not np.isfinite(data[FEATURES + [TARGET]].to_numpy(dtype=float)).all():
        raise ValueError("The aligned data contain an infinite or non-finite value.")

    print("Matched weekly observations per rabbit:")
    print(data.groupby(ANIMAL_COL)[WEEK_COL].nunique().to_string())
    print(f"Total: {len(data)} rabbit-week observations from {data[ANIMAL_COL].nunique()} rabbits")
    return data

def make_search(n_inner_folds):
    inner_cv = GroupKFold(n_splits=n_inner_folds)
    return GridSearchCV(
        estimator=XGBRegressor(
            objective="reg:squarederror", random_state=OUTER_SEED,
            n_jobs=1, verbosity=0,
        ),
        param_grid=PARAM_GRID,
        scoring="neg_root_mean_squared_error",
        cv=inner_cv,
        refit=True,
        n_jobs=-1,
        error_score="raise",
    )

def choose_inner_folds(groups):
    n_groups = len(np.unique(groups))
    n_splits = min(N_INNER_FOLDS, n_groups)
    if n_splits < 2:
        raise ValueError("Not enough training rabbits for grouped inner CV.")
    return n_splits

def shuffle_target_within_rabbit(y, groups, rng):

    shuffled = np.asarray(y, dtype=float).copy()
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        shuffled[idx] = rng.permutation(shuffled[idx])
    return shuffled

def mean_abs_shap(model, X_eval):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_eval)
    if isinstance(values, list):
        values = values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 0]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {values.shape}")
    return np.mean(np.abs(values), axis=0)

def fit_grouped_cv(X, y, groups, splitter, collect_shap=False, permute=False, seed=0):

    rng = np.random.default_rng(seed)
    y_fit = shuffle_target_within_rabbit(y, groups, rng) if permute else np.asarray(y)
    pred = np.full(len(y), np.nan)
    fold_metrics = []
    fold_shap = []
    best_params = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y_fit, groups), start=1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y_fit[train_idx]
        groups_train = groups[train_idx]
        search = make_search(choose_inner_folds(groups_train))
        search.fit(X_train, y_train, groups=groups_train)
        y_pred = search.predict(X_test)
        pred[test_idx] = y_pred
        best_params.append({"Fold": fold, **search.best_params_})

        if not permute:
            fold_metrics.append({
                "Fold": fold,
                "N_test": len(test_idx),
                "R2": r2_score(np.asarray(y)[test_idx], y_pred) if len(test_idx) > 1 else np.nan,
                "RMSE": np.sqrt(mean_squared_error(np.asarray(y)[test_idx], y_pred)),
                "MAE": mean_absolute_error(np.asarray(y)[test_idx], y_pred),
            })
        if collect_shap:
            fold_shap.append(mean_abs_shap(search.best_estimator_, X_test))

    if np.isnan(pred).any():
        raise RuntimeError("Some observations did not receive an out-of-fold prediction.")
    return pred, fold_metrics, fold_shap, best_params

def run_leave_one_rabbit_out(data):
    X = data[FEATURES].to_numpy(dtype=float)
    y = data[TARGET].to_numpy(dtype=float)
    groups = data[ANIMAL_COL].to_numpy()
    splitter = LeaveOneGroupOut()

    pred, fold_metrics, _, best_params = fit_grouped_cv(
        X, y, groups, splitter, collect_shap=False, permute=False, seed=OUTER_SEED
    )
    output = data[[ANIMAL_COL, WEEK_COL, TARGET]].copy()
    output["LOAO_predicted_AL_change"] = pred
    output["Residual"] = output[TARGET] - pred

    per_rabbit = []
    for rabbit, sub in output.groupby(ANIMAL_COL, sort=True):
        per_rabbit.append({
            "Rabbit": rabbit,
            "N": len(sub),
            "R2": r2_score(sub[TARGET], sub["LOAO_predicted_AL_change"]),
            "RMSE_percent_points": np.sqrt(mean_squared_error(sub[TARGET], sub["LOAO_predicted_AL_change"])),
            "MAE_percent_points": mean_absolute_error(sub[TARGET], sub["LOAO_predicted_AL_change"]),
        })

    pooled = {
        "N": len(output),
        "R2_pooled_OOF": r2_score(output[TARGET], output["LOAO_predicted_AL_change"]),
        "RMSE_percent_points": np.sqrt(mean_squared_error(output[TARGET], output["LOAO_predicted_AL_change"])),
        "MAE_percent_points": mean_absolute_error(output[TARGET], output["LOAO_predicted_AL_change"]),
    }
    return output, pd.DataFrame(per_rabbit), pd.DataFrame(fold_metrics), pd.DataFrame(best_params), pooled

def run_shap_robustness(data):
    X = data[FEATURES].to_numpy(dtype=float)
    y = data[TARGET].to_numpy(dtype=float)
    groups = data[ANIMAL_COL].to_numpy()
    cv = GroupKFold(n_splits=N_SHAP_FOLDS)

    _, _, observed_fold_shap, observed_params = fit_grouped_cv(
        X, y, groups, cv, collect_shap=True, permute=False, seed=SHAP_SEED
    )
    observed_fold_shap = np.vstack(observed_fold_shap)

    permuted_fold_means = []
    for p in range(N_PERMUTATIONS):
        _, _, null_fold_shap, _ = fit_grouped_cv(
            X, y, groups, cv, collect_shap=True, permute=True,
            seed=SHAP_SEED + p + 1,
        )
        permuted_fold_means.append(np.mean(np.vstack(null_fold_shap), axis=0))
        if (p + 1) % 10 == 0 or p == 0:
            print(f"Target permutations: {p + 1}/{N_PERMUTATIONS}")

    permuted = np.vstack(permuted_fold_means)
    observed_mean = np.mean(observed_fold_shap, axis=0)
    empirical_p = (1 + np.sum(permuted >= observed_mean[None, :], axis=0)) / (N_PERMUTATIONS + 1)
    shap_summary = pd.DataFrame({
        "Feature": FEATURES,
        "Permuted_mean_abs_SHAP": np.mean(permuted, axis=0),
        "Permuted_SD_abs_SHAP": np.std(permuted, axis=0, ddof=1),
        "Permuted_2.5_percentile": np.percentile(permuted, 2.5, axis=0),
        "Permuted_97.5_percentile": np.percentile(permuted, 97.5, axis=0),
        "Grouped_5fold_mean_abs_SHAP": observed_mean,
        "Grouped_5fold_SD_across_folds": np.std(observed_fold_shap, axis=0, ddof=1),
        "Permutation_empirical_p": empirical_p,
    })
    return shap_summary, observed_fold_shap, permuted, pd.DataFrame(observed_params)

def subject_specific_permutation(loao_predictions):

    sub = loao_predictions.loc[loao_predictions[ANIMAL_COL] == PERMUTED_RABBIT].copy()
    if sub.empty:
        raise ValueError(f"No held-out predictions found for {PERMUTED_RABBIT}.")

    y = sub[TARGET].to_numpy(dtype=float)
    pred = sub["LOAO_predicted_AL_change"].to_numpy(dtype=float)
    rng = np.random.default_rng(SHAP_SEED + 9000)
    one_permuted_y = rng.permutation(y)

    null_r2 = np.empty(N_SUBJECT_PERMUTATIONS)
    null_rmse = np.empty(N_SUBJECT_PERMUTATIONS)
    null_mae = np.empty(N_SUBJECT_PERMUTATIONS)
    for i in range(N_SUBJECT_PERMUTATIONS):
        y_perm = rng.permutation(y)
        null_r2[i] = r2_score(y_perm, pred)
        null_rmse[i] = np.sqrt(mean_squared_error(y_perm, pred))
        null_mae[i] = mean_absolute_error(y_perm, pred)

    observed_r2 = r2_score(y, pred)
    observed_rmse = np.sqrt(mean_squared_error(y, pred))
    observed_mae = mean_absolute_error(y, pred)
    summary = {
        "Rabbit": PERMUTED_RABBIT,
        "N": len(y),
        "Observed_R2": observed_r2,
        "Observed_RMSE_percent_points": observed_rmse,
        "Observed_MAE_percent_points": observed_mae,
        "Null_R2_mean": np.mean(null_r2),
        "Null_R2_2.5_percentile": np.percentile(null_r2, 2.5),
        "Null_R2_97.5_percentile": np.percentile(null_r2, 97.5),
        "Empirical_one_sided_p": (1 + np.sum(null_r2 >= observed_r2)) / (N_SUBJECT_PERMUTATIONS + 1),
        "N_permutations": N_SUBJECT_PERMUTATIONS,
    }
    scatter = sub[[ANIMAL_COL, WEEK_COL, TARGET, "LOAO_predicted_AL_change"]].copy()
    scatter["Permuted_AL_change"] = one_permuted_y
    return scatter, pd.DataFrame([summary]), null_r2

def make_figure(data, loao_predictions, shap_summary, subject_perm, subject_perm_summary):
    feature_order = shap_summary.sort_values(
        "Grouped_5fold_mean_abs_SHAP", ascending=True
    )["Feature"].tolist()
    labels = [FEATURE_LABELS.get(f, f) for f in feature_order]
    table = shap_summary.set_index("Feature").loc[feature_order]

    fig = plt.figure(figsize=(15.5, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[0, 2])

    sub3 = subject_perm
    y_actual = sub3[TARGET].to_numpy(dtype=float)
    y_perm = sub3["Permuted_AL_change"].to_numpy(dtype=float)
    y_pred = sub3["LOAO_predicted_AL_change"].to_numpy(dtype=float)
    ax_a.scatter(y_actual, y_pred, s=34, alpha=0.8, color="#2878B5", label="Observed")
    ax_a.scatter(y_perm, y_pred, s=38, alpha=0.8, color="#E07A24", marker="x", label="Sub3 target permuted")
    vals = np.r_[y_actual, y_perm, y_pred]
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    pad = max((hi - lo) * 0.06, 0.1)
    lo, hi = lo - pad, hi + pad
    ax_a.plot([lo, hi], [lo, hi], "--", color="red", linewidth=1.2)
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel("Axial-length change (%)")
    ax_a.set_ylabel("LOAO-predicted axial-length change (%)")
    ax_a.set_title(f"{PERMUTED_RABBIT}: observed vs permuted target", fontsize=11)
    perm_stat = subject_perm_summary.iloc[0]
    ax_a.text(0.04, 0.96,
              f"Observed R²={perm_stat['Observed_R2']:.2f}; permutation p={perm_stat['Empirical_one_sided_p']:.3f}",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=8)
    ax_a.text(0.03, 0.97, "A", transform=ax_a.transAxes,
              ha="left", va="top", fontweight="bold", fontsize=13)
    ax_a.legend(frameon=False, fontsize=7, loc="lower right")

    null_mean = table["Permuted_mean_abs_SHAP"].to_numpy()
    null_low = null_mean - table["Permuted_2.5_percentile"].to_numpy()
    null_high = table["Permuted_97.5_percentile"].to_numpy() - null_mean
    ypos = np.arange(len(labels))
    ax_b1.barh(ypos, null_mean, color="#2878B5", height=0.72)
    ax_b1.errorbar(null_mean, ypos, xerr=np.vstack([null_low, null_high]),
                   fmt="none", ecolor="black", elinewidth=0.7, capsize=2)
    ax_b1.set_yticks(ypos, labels)
    ax_b1.set_xlabel("Mean |SHAP value|")
    ax_b1.set_title(f"Permuted target (n={N_PERMUTATIONS})", fontsize=11)
    ax_b1.text(-0.18, 1.02, "B", transform=ax_b1.transAxes,
               ha="left", va="bottom", fontweight="bold", fontsize=13)

    cv_mean = table["Grouped_5fold_mean_abs_SHAP"].to_numpy()
    cv_sd = table["Grouped_5fold_SD_across_folds"].to_numpy()
    ax_b2.barh(ypos, cv_mean, color="#2878B5", height=0.72)
    ax_b2.errorbar(cv_mean, ypos, xerr=cv_sd, fmt="none", ecolor="black",
                   elinewidth=0.7, capsize=2)
    ax_b2.set_yticks(ypos, labels)
    ax_b2.set_xlabel("Mean |SHAP value|")
    ax_b2.set_title("5-fold grouped cross-validation", fontsize=11)

    fig.savefig(OUTPUT_DIR / "Fig_XGBoost_validation_SHAP.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "Fig_XGBoost_validation_SHAP.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.6), constrained_layout=True)
    null_r2 = subject_perm_summary.attrs.get("null_r2")
    if null_r2 is not None:
        ax.hist(null_r2, bins=30, color="#E07A24", alpha=0.8)
        ax.axvline(perm_stat["Observed_R2"], color="#2878B5", linestyle="--", linewidth=1.5,
                   label=f"Observed R² = {perm_stat['Observed_R2']:.2f}")
        ax.set_xlabel("R² after permuting sub3 target values")
        ax.set_ylabel("Permutation count")
        ax.set_title(f"{PERMUTED_RABBIT} permutation test")
        ax.legend(frameon=False)
        fig.savefig(OUTPUT_DIR / "Sub3_permutation_R2_null.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset()

    predictions, per_rabbit, fold_metrics, best_params, pooled = run_leave_one_rabbit_out(data)
    print("\nPer-rabbit leave-one-rabbit-out performance:")
    print(per_rabbit.to_string(index=False))
    print("\nPooled out-of-fold performance:")
    print(pooled)

    subject_perm, subject_perm_summary, subject_null_r2 = subject_specific_permutation(predictions)
    subject_perm_summary.attrs["null_r2"] = subject_null_r2

    shap_summary, observed_fold_shap, permuted_shap, shap_params = run_shap_robustness(data)
    make_figure(data, predictions, shap_summary, subject_perm, subject_perm_summary)

    with pd.ExcelWriter(OUTPUT_DIR / "XGBoost_LOAO_and_SHAP_results.xlsx", engine="openpyxl") as writer:
        data.to_excel(writer, sheet_name="Matched_data", index=False)
        predictions.to_excel(writer, sheet_name="LOAO_predictions", index=False)
        per_rabbit.to_excel(writer, sheet_name="Metrics_by_rabbit", index=False)
        fold_metrics.to_excel(writer, sheet_name="LOAO_fold_metrics", index=False)
        best_params.to_excel(writer, sheet_name="LOAO_best_parameters", index=False)
        pd.DataFrame([pooled]).to_excel(writer, sheet_name="Pooled_OOF_metrics", index=False)
        subject_perm.to_excel(writer, sheet_name="Sub3_permuted_targets", index=False)
        subject_perm_summary.to_excel(writer, sheet_name="Sub3_permutation_summary", index=False)
        shap_summary.to_excel(writer, sheet_name="SHAP_summary", index=False)
        shap_params.to_excel(writer, sheet_name="SHAP_CV_parameters", index=False)

    pd.DataFrame(observed_fold_shap, columns=FEATURES).to_csv(
        OUTPUT_DIR / "SHAP_grouped5fold_by_fold.csv", index=False
    )
    pd.DataFrame(permuted_shap, columns=FEATURES).to_csv(
        OUTPUT_DIR / "SHAP_permutation_null.csv", index=False
    )
    print(f"\nOutputs saved under: {OUTPUT_DIR}")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
