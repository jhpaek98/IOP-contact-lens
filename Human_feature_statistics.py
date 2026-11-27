import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from itertools import combinations

FILE_PATH = "Human_Feature_data.xlsx"
OUTPUT_PATH = "Human_Feature_statistics.xlsx"

GROUPS = [
    "Normal",
    "Myopia",
    "Glaucoma",
    "M+G"
]

N_BOOTSTRAP = 10000
RANDOM_SEED = 42

def bootstrap_mean_ci(values, n_boot=10000, seed=42):

    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0,
        len(values),
        size=(n_boot, len(values))
    )

    boot_means = values[indices].mean(axis=1)

    return (
        np.percentile(boot_means, 2.5),
        np.percentile(boot_means, 97.5)
    )

def rank_biserial(U, n1, n2):

    if n1 == 0 or n2 == 0:
        return np.nan

    return 2 * U / (n1 * n2) - 1

def bootstrap_rbc_ci(
    x,
    y,
    n_boot=10000,
    seed=42
):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    boot_effects = np.empty(n_boot)

    for i in range(n_boot):

        bx = rng.choice(
            x,
            size=len(x),
            replace=True
        )

        by = rng.choice(
            y,
            size=len(y),
            replace=True
        )

        greater = np.mean(
            bx[:, None] > by[None, :]
        )

        less = np.mean(
            bx[:, None] < by[None, :]
        )

        boot_effects[i] = greater - less

    return (
        np.percentile(boot_effects, 2.5),
        np.percentile(boot_effects, 97.5)
    )

all_rows = []

for group in GROUPS:

    df = pd.read_excel(
        FILE_PATH,
        sheet_name=group,
        header=1
    )

    df = df.dropna(
        axis=1,
        how="all"
    )

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    df["task"] = df["task"].ffill()

    subject_columns = [
        col
        for col in df.columns
        if str(col).lower().startswith("sub")
    ]

    for _, row in df.iterrows():

        task = row["task"]
        feature = row["feature"]

        if pd.isna(task) or pd.isna(feature):
            continue

        task = str(task).strip()
        feature = str(feature).strip()

        for subject in subject_columns:

            value = pd.to_numeric(
                row[subject],
                errors="coerce"
            )

            if pd.isna(value):
                continue

            all_rows.append({

                "Group": group,
                "Task": task,
                "Feature": feature,
                "Subject": str(subject),
                "Value": float(value)
            })

long_df = pd.DataFrame(all_rows)

print("\nGroups:")
print(long_df["Group"].unique())

print("\nTasks:")
print(long_df["Task"].unique())

print("\nFeatures:")
print(long_df["Feature"].unique())

print("\nNumber of features:")
print(long_df["Feature"].nunique())

descriptive_results = []

for group in GROUPS:

    for task in long_df["Task"].unique():

        for feature in long_df["Feature"].unique():

            values = long_df.loc[
                (long_df["Group"] == group)
                &
                (long_df["Task"] == task)
                &
                (long_df["Feature"] == feature),
                "Value"
            ].dropna().values

            if len(values) == 0:
                continue

            ci_low, ci_high = bootstrap_mean_ci(
                values,
                N_BOOTSTRAP,
                RANDOM_SEED
            )

            descriptive_results.append({

                "Group": group,
                "Task": task,
                "Feature": feature,

                "N": len(values),

                "Mean":
                    np.mean(values),

                "SD":
                    np.std(values, ddof=1),

                "95CI_lower":
                    ci_low,

                "95CI_upper":
                    ci_high
            })

descriptive_df = pd.DataFrame(
    descriptive_results
)

pairwise_results = []

group_pairs = list(
    combinations(GROUPS, 2)
)

for task in long_df["Task"].unique():

    for feature in long_df["Feature"].unique():

        for group1, group2 in group_pairs:

            x = long_df.loc[
                (long_df["Group"] == group1)
                &
                (long_df["Task"] == task)
                &
                (long_df["Feature"] == feature),
                "Value"
            ].dropna().values

            y = long_df.loc[
                (long_df["Group"] == group2)
                &
                (long_df["Task"] == task)
                &
                (long_df["Feature"] == feature),
                "Value"
            ].dropna().values

            if len(x) == 0 or len(y) == 0:
                continue

            U, raw_p = mannwhitneyu(
                x,
                y,
                alternative="two-sided",
                method="auto"
            )

            rbc = rank_biserial(
                U,
                len(x),
                len(y)
            )

            rbc_low, rbc_high = bootstrap_rbc_ci(
                x,
                y,
                N_BOOTSTRAP,
                RANDOM_SEED
            )

            pairwise_results.append({

                "Task":
                    task,

                "Feature":
                    feature,

                "Group1":
                    group1,

                "Group2":
                    group2,

                "N1":
                    len(x),

                "N2":
                    len(y),

                "Group1_mean":
                    np.mean(x),

                "Group2_mean":
                    np.mean(y),

                "Mann_Whitney_U":
                    U,

                "Raw_P":
                    raw_p,

                "Rank_biserial_effect":
                    rbc,

                "Effect_95CI_lower":
                    rbc_low,

                "Effect_95CI_upper":
                    rbc_high
            })

pairwise_df = pd.DataFrame(
    pairwise_results
)

pairwise_df["FDR_P"] = np.nan
pairwise_df["FDR_significant"] = False

for task in pairwise_df["Task"].unique():

    mask = (
        (pairwise_df["Task"] == task)
        &
        pairwise_df["Raw_P"].notna()
    )

    p_values = pairwise_df.loc[
        mask,
        "Raw_P"
    ].values

    reject, corrected_p, _, _ = multipletests(
        p_values,
        alpha=0.05,
        method="fdr_bh"
    )

    pairwise_df.loc[
        mask,
        "FDR_P"
    ] = corrected_p

    pairwise_df.loc[
        mask,
        "FDR_significant"
    ] = reject

def interpret_rbc(r):

    if pd.isna(r):
        return ""

    r = abs(r)

    if r < 0.1:
        return "Negligible"

    elif r < 0.3:
        return "Small"

    elif r < 0.5:
        return "Moderate"

    else:
        return "Large"

pairwise_df[
    "Effect_interpretation"
] = (
    pairwise_df[
        "Rank_biserial_effect"
    ].apply(
        interpret_rbc
    )
)

with pd.ExcelWriter(
    OUTPUT_PATH,
    engine="openpyxl"
) as writer:

    long_df.to_excel(
        writer,
        sheet_name="Human_data",
        index=False
    )

    descriptive_df.to_excel(
        writer,
        sheet_name="Descriptive_95CI",
        index=False
    )

    pairwise_df.to_excel(
        writer,
        sheet_name="Pairwise_MannWhitney",
        index=False
    )

print("\n======================================")
print("Analysis completed")
print("======================================")

print("Output:", OUTPUT_PATH)

print("\nNumber of tasks:",
      long_df["Task"].nunique())

print("Number of features:",
      long_df["Feature"].nunique())

print("Number of group pairs:",
      len(group_pairs))

print("Total pairwise tests:",
      len(pairwise_df))

print("\nFDR significant comparisons:",
      pairwise_df["FDR_significant"].sum())
