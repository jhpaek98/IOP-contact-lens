
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


FILE_PATH = "Gl_features.xlsx"

SHEETS = [
    "sub1",
    "sub2",
    "sub3",
    "sub4",
    "sub5",
]

FEATURE_NAMES = [
    "IOPmax",
    "IOPini",
    "IOPrec",
    "Slopeinc",
    "Slopedec",
    "Assymetry index",
    "AUC",
    "CL",
    "IOPchan",
    "SD",
    "CV",
    "AUCinc",
    "AUCdec",
    "IOPres",
    "AUCabove",
    "T_50_dec",
]

BASE_PARAMS = dict(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.025,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=4321,
    n_jobs=-1,
)

N_PERMUTATIONS = 10000
PERM_RANDOM_STATE = 777
TOP_K_PERM = 10

OUTPUT_DIR = "."
PERM_OUTPUT_EXCEL = os.path.join(
    OUTPUT_DIR,
    "Rabbit_Glaucoma_XGB_SHAP_permutation_test.xlsx"
)
PERM_OUTPUT_FIGURE = os.path.join(
    OUTPUT_DIR,
    "Rabbit_Glaucoma_XGB_SHAP_permutation_test.png"
)


def parse_day_label(value):


    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    m = re.search(r"day\s*([+-]?\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)

    if m is None:
        return np.nan

    return float(m.group(1))


def load_horizontal_sheet(file_path, sheet_name, feature_names):


    raw = pd.read_excel(
        file_path,
        sheet_name=sheet_name,
        header=None,
    )

    if raw.shape[0] < 3 or raw.shape[1] < 2:
        raise ValueError(
            f"Sheet '{sheet_name}' does not have the expected horizontal layout."
        )

                                                          
    day_header = raw.iloc[0, 1:].copy()
    day_header = day_header.ffill()

    day_values = day_header.map(parse_day_label)

    if day_values.isna().any():
        bad_cols = list(np.where(day_values.isna().to_numpy())[0] + 2)
        raise ValueError(
            f"Could not identify Day labels in sheet '{sheet_name}'. "
            f"Problematic Excel columns: {bad_cols}"
        )
                                              
                                                              
    row_labels = raw.iloc[:, 0].astype(str).str.strip()

    feature_rows = {}

    for feature in feature_names:
        matches = np.where(row_labels.to_numpy() == feature)[0]

        if len(matches) == 0:
            raise ValueError(
                f"Feature '{feature}' was not found in the first column "
                f"of sheet '{sheet_name}'.\n"
                f"Available row labels:\n{row_labels.tolist()}"
            )

        feature_rows[feature] = int(matches[0])                                               
                                                              
    sample_dict = {
        "rabbit": [sheet_name] * (raw.shape[1] - 1),
        "day": day_values.to_numpy(dtype=float),
        "sample_column": np.arange(2, raw.shape[1] + 1),
    }

    for feature, row_idx in feature_rows.items():
        sample_dict[feature] = pd.to_numeric(
            raw.iloc[row_idx, 1:],
            errors="coerce"
        ).to_numpy()

    df = pd.DataFrame(sample_dict)

                                          
    required = ["day"] + feature_names
    before = len(df)

    df = df.dropna(subset=required).reset_index(drop=True)

    dropped = before - len(df)

    if dropped > 0:
        print(
            f"{sheet_name}: dropped {dropped} sample(s) because of missing/non-numeric values."
        )

    return df

print("=" * 72)
print("RABBIT GLAUCOMA XGBOOST SHAP PERMUTATION TEST")
print("=" * 72)

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        f"Excel file not found:\n{FILE_PATH}\n\n"
        "Edit FILE_PATH at the top of the script."
    )

excel_file = pd.ExcelFile(FILE_PATH)

missing_sheets = [s for s in SHEETS if s not in excel_file.sheet_names]

if missing_sheets:
    raise ValueError(
        "Missing sheet(s): " + ", ".join(missing_sheets)
    )

rabbit_dfs = {}
all_parts = []

for rabbit in SHEETS:
    rabbit_df = load_horizontal_sheet(
        FILE_PATH,
        rabbit,
        FEATURE_NAMES,
    )

    rabbit_dfs[rabbit] = rabbit_df
    all_parts.append(rabbit_df)

    day_counts = (
        rabbit_df
        .groupby("day")
        .size()
        .sort_index()
    )

    print(
        f"\n{rabbit}: {len(rabbit_df)} samples loaded"
    )
    print(
        "  Days:",
        ", ".join(
            f"{day:g} ({n})"
            for day, n in day_counts.items()
        )
    )

full_df = pd.concat(
    all_parts,
    ignore_index=True
)

print("\n" + "=" * 72)
print("DATA CHECK")
print("=" * 72)

print("Rabbits:", SHEETS)
print("Number of rabbits:", len(SHEETS))
print("Total measurements:", len(full_df))
print("Number of features:", len(FEATURE_NAMES))

print("\nMeasurements per rabbit:")
print(full_df.groupby("rabbit").size())

print("\nMeasurements per day:")
print(full_df.groupby("day").size().sort_index())

print("\nFirst 5 converted rows:")
print(
    full_df[
        ["rabbit", "day"] + FEATURE_NAMES
    ]
    .head()
    .to_string(index=False)
)


                                                              
                          
                                                              

X = (
    full_df[FEATURE_NAMES]
    .to_numpy(dtype=float)
)

y = (
    full_df["day"]
    .to_numpy(dtype=float)
)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


                                                              
                           
                                                              

print("\n" + "=" * 72)
print("ORIGINAL MODEL")
print("=" * 72)

original_model = XGBRegressor(
    **BASE_PARAMS
)

original_model.fit(
    X_scaled,
    y
)


                                                              
                             
                                                              

original_explainer = shap.TreeExplainer(
    original_model
)

original_shap = original_explainer.shap_values(
    X_scaled
)

original_importance = np.mean(
    np.abs(original_shap),
    axis=0
)

original_order = np.argsort(
    original_importance
)[::-1]

original_rank = np.empty(
    len(FEATURE_NAMES),
    dtype=int
)

original_rank[original_order] = np.arange(
    1,
    len(FEATURE_NAMES) + 1
)

original_df = pd.DataFrame({
    "Feature": FEATURE_NAMES,
    "Original_Mean_abs_SHAP": original_importance,
    "Original_rank": original_rank,
}).sort_values(
    "Original_Mean_abs_SHAP",
    ascending=False
).reset_index(drop=True)

print(
    original_df.to_string(
        index=False
    )
)


                                                              
                                
                                                              

n_features = len(FEATURE_NAMES)

perm_importance = np.zeros(
    (N_PERMUTATIONS, n_features),
    dtype=float
)

perm_rank = np.zeros(
    (N_PERMUTATIONS, n_features),
    dtype=int
)

rng = np.random.default_rng(
    PERM_RANDOM_STATE
)

                                                          
rabbit_indices = {
    rabbit: full_df.index[
        full_df["rabbit"] == rabbit
    ].to_numpy()
    for rabbit in SHEETS
}

print("\n" + "=" * 72)
print(f"RUNNING {N_PERMUTATIONS} PERMUTATIONS")
print("=" * 72)


                                                              
                     
                                                              

for p in range(N_PERMUTATIONS):

                                                                  
    y_permuted = y.copy()

    for rabbit in SHEETS:
        idx = rabbit_indices[rabbit]
        y_permuted[idx] = rng.permutation(
            y[idx]
        )

    perm_params = {
        **BASE_PARAMS,
        "random_state": BASE_PARAMS["random_state"] + 10000 + p,
    }

    model_perm = XGBRegressor(
        **perm_params
    )

    model_perm.fit(
        X_scaled,
        y_permuted
    )

    explainer_perm = shap.TreeExplainer(
        model_perm
    )

    shap_perm = explainer_perm.shap_values(
        X_scaled
    )

    imp = np.mean(
        np.abs(shap_perm),
        axis=0
    )

    perm_importance[p, :] = imp

    order = np.argsort(
        imp
    )[::-1]

    ranks = np.empty(
        n_features,
        dtype=int
    )

    ranks[order] = np.arange(
        1,
        n_features + 1
    )

    perm_rank[p, :] = ranks

    if p == 0 or (p + 1) % 100 == 0:
        print(
            f"Permutation {p + 1}/{N_PERMUTATIONS}"
        )

print("\nPermutation complete.")


                                                              
                                  
                                                              

perm_mean = np.mean(
    perm_importance,
    axis=0
)

perm_median = np.median(
    perm_importance,
    axis=0
)

perm_ci_lower = np.percentile(
    perm_importance,
    2.5,
    axis=0
)

perm_ci_upper = np.percentile(
    perm_importance,
    97.5,
    axis=0
)


                                                              
                                   
 
                                                    
                                  
 
                        
                                                              

empirical_p = np.zeros(
    n_features,
    dtype=float
)

for j in range(n_features):
    empirical_p[j] = (
        1
        + np.sum(
            perm_importance[:, j]
            >= original_importance[j]
        )
    ) / (
        N_PERMUTATIONS + 1
    )


                                                              
                            
                                                              

reject_fdr, p_fdr, _, _ = multipletests(
    empirical_p,
    alpha=0.05,
    method="fdr_bh",
)


                                                              
                                      
                                                              

importance_ratio = (
    original_importance
    /
    np.where(
        perm_mean == 0,
        np.nan,
        perm_mean
    )
)


                                                              
                            
                                                              

perm_median_rank = np.median(
    perm_rank,
    axis=0
)

perm_rank_q1 = np.percentile(
    perm_rank,
    25,
    axis=0
)

perm_rank_q3 = np.percentile(
    perm_rank,
    75,
    axis=0
)


                                                              
                  
                                                              

permutation_df = pd.DataFrame({
    "Feature": FEATURE_NAMES,
    "Original_Mean_abs_SHAP": original_importance,
    "Original_rank": original_rank,
    "Permutation_mean_abs_SHAP": perm_mean,
    "Permutation_median_abs_SHAP": perm_median,
    "Permutation_95CI_lower": perm_ci_lower,
    "Permutation_95CI_upper": perm_ci_upper,
    "Original_to_null_ratio": importance_ratio,
    "Permutation_P": empirical_p,
    "FDR_P": p_fdr,
    "FDR_significant": reject_fdr,
    "Null_median_rank": perm_median_rank,
    "Null_rank_Q1": perm_rank_q1,
    "Null_rank_Q3": perm_rank_q3,
})

permutation_df = (
    permutation_df
    .sort_values(
        "Original_Mean_abs_SHAP",
        ascending=False
    )
    .reset_index(drop=True)
)

print("\n" + "=" * 72)
print("PERMUTATION RESULTS")
print("=" * 72)

print(
    permutation_df[
        [
            "Feature",
            "Original_Mean_abs_SHAP",
            "Original_rank",
            "Permutation_mean_abs_SHAP",
            "Original_to_null_ratio",
            "Permutation_P",
            "FDR_P",
            "FDR_significant",
        ]
    ].to_string(index=False)
)


                                                              
                               
                                                              

significant_df = (
    permutation_df[
        permutation_df["FDR_significant"]
    ]
    .copy()
)

print("\n" + "=" * 72)
print("FDR-SIGNIFICANT FEATURES")
print("=" * 72)

if len(significant_df) == 0:
    print(
        "No features remained significant after FDR correction."
    )
else:
    print(
        significant_df[
            [
                "Feature",
                "Original_rank",
                "Permutation_P",
                "FDR_P",
                "Original_to_null_ratio",
            ]
        ].to_string(index=False)
    )


                                                              
            
                                                              

plot_df = (
    permutation_df
    .head(TOP_K_PERM)
    .copy()
    .iloc[::-1]
    .reset_index(drop=True)
)

orig = plot_df[
    "Original_Mean_abs_SHAP"
].to_numpy()

null_mean = plot_df[
    "Permutation_mean_abs_SHAP"
].to_numpy()

null_low = plot_df[
    "Permutation_95CI_lower"
].to_numpy()

null_high = plot_df[
    "Permutation_95CI_upper"
].to_numpy()

null_left = np.maximum(
    null_mean - null_low,
    0
)

null_right = np.maximum(
    null_high - null_mean,
    0
)

null_xerr = np.vstack([
    null_left,
    null_right
])

ypos = np.arange(
    len(plot_df)
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.scatter(
    orig,
    ypos,
    s=65,
    label="Original SHAP",
    zorder=3,
)

ax.errorbar(
    null_mean,
    ypos,
    xerr=null_xerr,
    fmt="o",
    capsize=4,
    label="Permutation null (95% range)",
    zorder=2,
)

ax.set_yticks(ypos)
ax.set_yticklabels(
    plot_df["Feature"]
)

ax.set_xlabel(
    "Mean |SHAP value|"
)

ax.set_title(
    "Glaucoma: Original SHAP vs Permutation Null"
)

ax.legend(
    frameon=False
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig(
    PERM_OUTPUT_FIGURE,
    dpi=600,
    bbox_inches="tight",
)

plt.show()
plt.close()


                                                              
                            
                                                              

perm_importance_df = pd.DataFrame(
    perm_importance,
    columns=FEATURE_NAMES
)

perm_importance_df.insert(
    0,
    "Permutation_iteration",
    np.arange(
        1,
        N_PERMUTATIONS + 1
    )
)

perm_rank_df = pd.DataFrame(
    perm_rank,
    columns=FEATURE_NAMES
)

perm_rank_df.insert(
    0,
    "Permutation_iteration",
    np.arange(
        1,
        N_PERMUTATIONS + 1
    )
)


                                                              
                          
                                                              

analysis_info = pd.DataFrame({
    "Item": [
        "Disease model",
        "Number of rabbits",
        "Total measurements",
        "Measurements per rabbit",
        "Number of features",
        "Target",
        "Target days",
        "Permutation repetitions",
        "Permutation strategy",
        "Multiple comparison correction",
        "Input layout",
    ],
    "Value": [
        "Glaucoma",
        len(SHEETS),
        len(full_df),
        "; ".join(
            f"{r}: {len(rabbit_dfs[r])}"
            for r in SHEETS
        ),
        len(FEATURE_NAMES),
        "Day",
        ", ".join(
            f"{d:g}"
            for d in sorted(full_df["day"].unique())
        ),
        N_PERMUTATIONS,
        "Day labels shuffled within each rabbit",
        "Benjamini-Hochberg FDR",
        "Features in rows; samples in columns",
    ],
})


                                                              
                                   
                                                              

converted_data = full_df[
    ["rabbit", "day", "sample_column"] + FEATURE_NAMES
].copy()

with pd.ExcelWriter(
    PERM_OUTPUT_EXCEL,
    engine="openpyxl",
) as writer:

    converted_data.to_excel(
        writer,
        sheet_name="Converted_input_data",
        index=False,
    )

    original_df.to_excel(
        writer,
        sheet_name="Original_SHAP",
        index=False,
    )

    permutation_df.to_excel(
        writer,
        sheet_name="Permutation_summary",
        index=False,
    )

    significant_df.to_excel(
        writer,
        sheet_name="FDR_significant",
        index=False,
    )

    perm_importance_df.to_excel(
        writer,
        sheet_name="Permutation_SHAP_raw",
        index=False,
    )

    perm_rank_df.to_excel(
        writer,
        sheet_name="Permutation_rank_raw",
        index=False,
    )

    analysis_info.to_excel(
        writer,
        sheet_name="Analysis_info",
        index=False,
    )


                                                              
              
                                                              

print("\n" + "=" * 72)
print("GLAUCOMA PERMUTATION ANALYSIS COMPLETE")
print("=" * 72)

print("Saved Excel:")
print(PERM_OUTPUT_EXCEL)

print("\nSaved figure:")
print(PERM_OUTPUT_FIGURE)
