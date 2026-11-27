import numpy as np
import pandas as pd

from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from statsmodels.stats.multitest import multipletests

FILE_PATH = "Gl_features.xlsx"
OUTPUT_PATH = "Glaucoma_rabbit_statistics.xlsx"

SHEETS = ["sub1", "sub2", "sub3", "sub4", "sub5"]

ANALYSIS_DAYS = [
    "Day -2",
    "Day 0",
    "Day 2",
    "Day 4",
    "Day 7"
]

BASELINE_DAY = "Day -2"

N_BOOTSTRAP = 10000
RANDOM_SEED = 42

def bootstrap_mean_ci(values, n_boot=10000, seed=42):

    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    boot = []

    for _ in range(n_boot):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )

        boot.append(
            np.mean(sample)
        )

    return (
        np.percentile(boot, 2.5),
        np.percentile(boot, 97.5)
    )

def bootstrap_difference_ci(x, y, n_boot=10000, seed=42):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = ~(np.isnan(x) | np.isnan(y))

    x = x[mask]
    y = y[mask]

    if len(x) == 0:
        return np.nan, np.nan

    difference = y - x

    rng = np.random.default_rng(seed)

    boot = []

    for _ in range(n_boot):

        idx = rng.integers(
            0,
            len(difference),
            len(difference)
        )

        boot.append(
            np.mean(difference[idx])
        )

    return (
        np.percentile(boot, 2.5),
        np.percentile(boot, 97.5)
    )

def paired_rank_biserial(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = ~(np.isnan(x) | np.isnan(y))

    diff = y[mask] - x[mask]

    diff = diff[diff != 0]

    if len(diff) == 0:
        return np.nan

    ranks = rankdata(
        np.abs(diff)
    )

    positive = np.sum(
        ranks[diff > 0]
    )

    negative = np.sum(
        ranks[diff < 0]
    )

    total = positive + negative

    if total == 0:
        return np.nan

    return (
        positive - negative
    ) / total

daily_rows = []

for rabbit in SHEETS:

    df = pd.read_excel(
        FILE_PATH,
        sheet_name=rabbit
    )

    day_starts = []

    for col_idx, col_name in enumerate(df.columns):

        name = str(col_name).strip()

        if name.startswith("Day "):

            day_starts.append(
                (col_idx, name)
            )

    feature_df = df.iloc[1:].copy()

    for _, row in feature_df.iterrows():

        feature = row.iloc[0]

        if pd.isna(feature):
            continue

        feature = str(feature).strip()

        for col_idx, day in day_starts:

            values = []

            for c in range(
                col_idx,
                min(col_idx + 5, len(df.columns))
            ):

                value = pd.to_numeric(
                    row.iloc[c],
                    errors="coerce"
                )

                if not pd.isna(value):
                    values.append(value)

            daily_mean = (
                np.mean(values)
                if len(values) > 0
                else np.nan
            )

            daily_rows.append({
                "Rabbit": rabbit,
                "Feature": feature,
                "Day": day,
                "N_stressor_measurements": len(values),
                "Daily_mean": daily_mean
            })

daily_df = pd.DataFrame(daily_rows)

print("\nDetected features:")
print(daily_df["Feature"].unique())

print("\nDetected days:")
print(daily_df["Day"].unique())

print("\nNumber of stressor measurements:")
print(
    daily_df["N_stressor_measurements"]
    .value_counts()
    .sort_index()
)

print("\nExample:")
print(
    daily_df.head(20)
)

descriptive_results = []

for feature in daily_df["Feature"].unique():

    for day in ANALYSIS_DAYS:

        values = daily_df.loc[
            (daily_df["Feature"] == feature)
            &
            (daily_df["Day"] == day),
            "Daily_mean"
        ].dropna().values

        if len(values) == 0:
            continue

        ci_low, ci_high = bootstrap_mean_ci(
            values,
            n_boot=N_BOOTSTRAP,
            seed=RANDOM_SEED
        )

        descriptive_results.append({

            "Feature": feature,
            "Day": day,

            "N_rabbits": len(values),

            "Mean": np.mean(values),

            "SD": (
                np.std(values, ddof=1)
                if len(values) > 1
                else np.nan
            ),

            "95CI_lower": ci_low,
            "95CI_upper": ci_high
        })

descriptive_df = pd.DataFrame(
    descriptive_results
)

friedman_results = []

for feature in daily_df["Feature"].unique():

    temp = daily_df[
        (daily_df["Feature"] == feature)
        &
        (daily_df["Day"].isin(ANALYSIS_DAYS))
    ]

    pivot = temp.pivot(
        index="Rabbit",
        columns="Day",
        values="Daily_mean"
    )

    available_days = [
        day for day in ANALYSIS_DAYS
        if day in pivot.columns
    ]

    pivot = pivot[
        available_days
    ].dropna()

    n = len(pivot)
    k = len(available_days)

    if n < 2 or k < 3:
        continue

    groups = [
        pivot[day].values
        for day in available_days
    ]

    try:

        chi2, p = friedmanchisquare(
            *groups
        )

    except ValueError:

        chi2 = np.nan
        p = np.nan

    if not np.isnan(chi2):

        kendalls_w = (
            chi2 /
            (n * (k - 1))
        )

    else:
        kendalls_w = np.nan

    friedman_results.append({

        "Feature": feature,

        "N_rabbits": n,

        "N_days": k,

        "Days": ", ".join(
            available_days
        ),

        "Friedman_chi2": chi2,

        "Raw_P": p,

        "Kendalls_W":
            kendalls_w
    })

friedman_df = pd.DataFrame(
    friedman_results
)

friedman_df["FDR_P"] = np.nan
friedman_df["FDR_significant"] = False

valid = friedman_df[
    "Raw_P"
].notna()

if valid.sum() > 0:

    reject, corrected_p, _, _ = multipletests(

        friedman_df.loc[
            valid,
            "Raw_P"
        ],

        alpha=0.05,

        method="fdr_bh"
    )

    friedman_df.loc[
        valid,
        "FDR_P"
    ] = corrected_p

    friedman_df.loc[
        valid,
        "FDR_significant"
    ] = reject

def interpret_kendall_w(w):

    if pd.isna(w):
        return ""

    if w < 0.1:
        return "Very small"

    elif w < 0.3:
        return "Small"

    elif w < 0.5:
        return "Moderate"

    else:
        return "Large"

friedman_df[
    "Effect_interpretation"
] = (
    friedman_df[
        "Kendalls_W"
    ].apply(
        interpret_kendall_w
    )
)

posthoc_results = []

comparison_days = [
    day for day in ANALYSIS_DAYS
    if day != BASELINE_DAY
]

for feature in daily_df["Feature"].unique():

    temp = daily_df[
        daily_df["Feature"] == feature
    ]

    baseline = (
        temp[
            temp["Day"] == BASELINE_DAY
        ]
        .set_index("Rabbit")[
            "Daily_mean"
        ]
    )

    for day in comparison_days:

        comparison = (
            temp[
                temp["Day"] == day
            ]
            .set_index("Rabbit")[
                "Daily_mean"
            ]
        )

        paired = pd.concat(
            [
                baseline,
                comparison
            ],
            axis=1,
            keys=[
                "Baseline",
                "Comparison"
            ]
        ).dropna()

        if len(paired) == 0:
            continue

        x = paired[
            "Baseline"
        ].values

        y = paired[
            "Comparison"
        ].values

        try:

            stat, p = wilcoxon(
                x,
                y,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto"
            )

        except ValueError:

            stat = np.nan
            p = np.nan

        effect = paired_rank_biserial(
            x,
            y
        )

        mean_diff = np.mean(
            y - x
        )

        ci_low, ci_high = (
            bootstrap_difference_ci(
                x,
                y,
                n_boot=N_BOOTSTRAP,
                seed=RANDOM_SEED
            )
        )

        diff = y - x

        n_increased = np.sum(
            diff > 0
        )

        n_decreased = np.sum(
            diff < 0
        )

        n_unchanged = np.sum(
            diff == 0
        )

        posthoc_results.append({

            "Feature":
                feature,

            "Comparison":
                f"{BASELINE_DAY} vs {day}",

            "Comparison_day":
                day,

            "N_rabbits":
                len(paired),

            "Baseline_mean":
                np.mean(x),

            "Comparison_mean":
                np.mean(y),

            "Mean_difference":
                mean_diff,

            "Difference_95CI_lower":
                ci_low,

            "Difference_95CI_upper":
                ci_high,

            "Rabbits_increased":
                n_increased,

            "Rabbits_decreased":
                n_decreased,

            "Rabbits_unchanged":
                n_unchanged,

            "Wilcoxon_W":
                stat,

            "Raw_P":
                p,

            "Rank_biserial_effect":
                effect
        })

posthoc_df = pd.DataFrame(
    posthoc_results
)

posthoc_df[
    "Holm_adjusted_P"
] = np.nan

posthoc_df[
    "Holm_significant"
] = False

for feature in posthoc_df[
    "Feature"
].unique():

    mask = (
        (posthoc_df["Feature"] == feature)
        &
        posthoc_df["Raw_P"].notna()
    )

    p_values = posthoc_df.loc[
        mask,
        "Raw_P"
    ]

    if len(p_values) == 0:
        continue

    reject, p_adjusted, _, _ = (
        multipletests(
            p_values,
            alpha=0.05,
            method="holm"
        )
    )

    posthoc_df.loc[
        mask,
        "Holm_adjusted_P"
    ] = p_adjusted

    posthoc_df.loc[
        mask,
        "Holm_significant"
    ] = reject

with pd.ExcelWriter(
    OUTPUT_PATH,
    engine="openpyxl"
) as writer:

    daily_df.to_excel(
        writer,
        sheet_name="Rabbit_daily_means",
        index=False
    )

    descriptive_df.to_excel(
        writer,
        sheet_name="Descriptive_95CI",
        index=False
    )

    friedman_df.to_excel(
        writer,
        sheet_name="Friedman_primary",
        index=False
    )

    posthoc_df.to_excel(
        writer,
        sheet_name="Posthoc_Wilcoxon",
        index=False
    )

print("\n========================================")
print("Analysis completed")
print("========================================")

print("Output:", OUTPUT_PATH)

print("\nNumber of rabbits:")
print(
    daily_df["Rabbit"].nunique()
)

print("\nNumber of features:")
print(
    daily_df["Feature"].nunique()
)

print("\nPrimary analysis days:")
print(
    ANALYSIS_DAYS
)
