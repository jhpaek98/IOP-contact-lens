import numpy as np
import pandas as pd

from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from statsmodels.stats.multitest import multipletests

FILE_PATH = "Rabbit_Myopia_Feature Data.xlsx"
OUTPUT_PATH = "Rabbit_Myopia_statistics.xlsx"

SHEETS = [
    "sub1",
    "sub2",
    "sub3",
    "sub4",
    "sub5",
    "sub6",
    "sub7",
    "sub 8"
]

BASELINE_WEEK = -2.0

N_BOOTSTRAP = 10000
RANDOM_SEED = 42

def bootstrap_mean_ci(values, n_boot=10000, seed=42):

    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) == 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    boot_means = []

    for _ in range(n_boot):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )

        boot_means.append(
            np.mean(sample)
        )

    lower = np.percentile(
        boot_means,
        2.5
    )

    upper = np.percentile(
        boot_means,
        97.5
    )

    return lower, upper

def bootstrap_difference_ci(
    x,
    y,
    n_boot=10000,
    seed=42
):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = ~(
        np.isnan(x) |
        np.isnan(y)
    )

    x = x[mask]
    y = y[mask]

    if len(x) == 0:
        return np.nan, np.nan

    diff = y - x

    rng = np.random.default_rng(seed)

    boot = []

    for _ in range(n_boot):

        idx = rng.integers(
            0,
            len(diff),
            len(diff)
        )

        boot.append(
            np.mean(diff[idx])
        )

    return (
        np.percentile(boot, 2.5),
        np.percentile(boot, 97.5)
    )

def paired_rank_biserial(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = ~(
        np.isnan(x) |
        np.isnan(y)
    )

    diff = y[mask] - x[mask]

    diff = diff[
        diff != 0
    ]

    if len(diff) == 0:
        return np.nan

    ranks = rankdata(
        np.abs(diff)
    )

    positive_rank = np.sum(
        ranks[diff > 0]
    )

    negative_rank = np.sum(
        ranks[diff < 0]
    )

    total = (
        positive_rank +
        negative_rank
    )

    if total == 0:
        return np.nan

    return (
        positive_rank -
        negative_rank
    ) / total

all_rows = []

for rabbit in SHEETS:

    df = pd.read_excel(
        FILE_PATH,
        sheet_name=rabbit
    )

    df = df.dropna(
        axis=1,
        how="all"
    )

    if "Week" not in df.columns:

        raise ValueError(
            f"{rabbit}: Week column not found."
        )

    rename_dict = {
        "Assymetry index":
            "Asymmetry index"
    }

    df = df.rename(
        columns=rename_dict
    )

    feature_columns = [
        col for col in df.columns
        if col != "Week"
    ]

    for _, row in df.iterrows():

        week = pd.to_numeric(
            row["Week"],
            errors="coerce"
        )

        if pd.isna(week):
            continue

        for feature in feature_columns:

            value = pd.to_numeric(
                row[feature],
                errors="coerce"
            )

            if pd.isna(value):
                continue

            all_rows.append({

                "Rabbit": rabbit,

                "Week":
                    float(week),

                "Feature":
                    feature,

                "Value":
                    float(value)
            })

long_df = pd.DataFrame(
    all_rows
)

print(
    "\nNumber of rabbits:",
    long_df["Rabbit"].nunique()
)

print(
    "\nNumber of features:",
    long_df["Feature"].nunique()
)

print(
    "\nFeatures:"
)

print(
    long_df[
        "Feature"
    ].unique()
)

print(
    "\nWeeks:"
)

print(
    sorted(
        long_df[
            "Week"
        ].unique()
    )
)

descriptive_results = []

for feature in long_df[
    "Feature"
].unique():

    feature_df = long_df[
        long_df["Feature"] == feature
    ]

    for week in sorted(
        feature_df["Week"].unique()
    ):

        values = (
            feature_df.loc[
                feature_df[
                    "Week"
                ] == week,
                "Value"
            ]
            .dropna()
            .values
        )

        if len(values) == 0:
            continue

        mean_value = np.mean(
            values
        )

        sd_value = (
            np.std(
                values,
                ddof=1
            )
            if len(values) > 1
            else np.nan
        )

        ci_low, ci_high = (
            bootstrap_mean_ci(
                values,
                n_boot=N_BOOTSTRAP,
                seed=RANDOM_SEED
            )
        )

        descriptive_results.append({

            "Feature":
                feature,

            "Week":
                week,

            "N_rabbits":
                len(values),

            "Mean":
                mean_value,

            "SD":
                sd_value,

            "95CI_lower":
                ci_low,

            "95CI_upper":
                ci_high
        })

descriptive_df = pd.DataFrame(
    descriptive_results
)

friedman_results = []

all_weeks = sorted(
    long_df[
        "Week"
    ].unique()
)

for feature in long_df[
    "Feature"
].unique():

    temp = long_df[
        long_df[
            "Feature"
        ] == feature
    ]

    pivot = temp.pivot(
        index="Rabbit",
        columns="Week",
        values="Value"
    )

    available_weeks = [
        week
        for week in all_weeks
        if week in pivot.columns
    ]

    pivot = pivot[
        available_weeks
    ]

    pivot = pivot.dropna()

    n = len(pivot)
    k = len(
        available_weeks
    )

    if n < 2 or k < 3:
        continue

    groups = [
        pivot[
            week
        ].values

        for week
        in available_weeks
    ]

    try:

        chi2, p = (
            friedmanchisquare(
                *groups
            )
        )

    except ValueError:

        chi2 = np.nan
        p = np.nan

    if (
        not np.isnan(chi2)
        and n > 0
        and k > 1
    ):

        kendalls_w = (
            chi2 /
            (
                n *
                (k - 1)
            )
        )

    else:

        kendalls_w = np.nan

    friedman_results.append({

        "Feature":
            feature,

        "N_rabbits":
            n,

        "N_weeks":
            k,

        "Weeks":
            ", ".join(
                map(
                    str,
                    available_weeks
                )
            ),

        "Friedman_chi2":
            chi2,

        "Raw_P":
            p,

        "Kendalls_W":
            kendalls_w
    })

friedman_df = pd.DataFrame(
    friedman_results
)

friedman_df[
    "FDR_P"
] = np.nan

friedman_df[
    "FDR_significant"
] = False

valid = (
    friedman_df[
        "Raw_P"
    ].notna()
)

if valid.sum() > 0:

    reject, p_adjusted, _, _ = (
        multipletests(

            friedman_df.loc[
                valid,
                "Raw_P"
            ],

            alpha=0.05,

            method="fdr_bh"
        )
    )

    friedman_df.loc[
        valid,
        "FDR_P"
    ] = p_adjusted

    friedman_df.loc[
        valid,
        "FDR_significant"
    ] = reject

def interpret_kendalls_w(w):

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
        interpret_kendalls_w
    )
)

posthoc_results = []

followup_weeks = [
    week
    for week in all_weeks
    if week != BASELINE_WEEK
]

for feature in long_df[
    "Feature"
].unique():

    feature_df = long_df[
        long_df[
            "Feature"
        ] == feature
    ]

    baseline = (
        feature_df[
            feature_df[
                "Week"
            ] == BASELINE_WEEK
        ]
        .set_index(
            "Rabbit"
        )["Value"]
    )

    for week in followup_weeks:

        comparison = (
            feature_df[
                feature_df[
                    "Week"
                ] == week
            ]
            .set_index(
                "Rabbit"
            )["Value"]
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

            W, raw_p = (
                wilcoxon(
                    x,
                    y,
                    alternative="two-sided",
                    zero_method="wilcox",
                    method="auto"
                )
            )

        except ValueError:

            W = np.nan
            raw_p = np.nan

        effect = (
            paired_rank_biserial(
                x,
                y
            )
        )

        mean_difference = (
            np.mean(
                y - x
            )
        )

        diff_low, diff_high = (
            bootstrap_difference_ci(
                x,
                y,
                n_boot=N_BOOTSTRAP,
                seed=RANDOM_SEED
            )
        )

        diff = y - x

        n_increased = int(
            np.sum(
                diff > 0
            )
        )

        n_decreased = int(
            np.sum(
                diff < 0
            )
        )

        n_unchanged = int(
            np.sum(
                diff == 0
            )
        )

        posthoc_results.append({

            "Feature":
                feature,

            "Baseline_week":
                BASELINE_WEEK,

            "Comparison_week":
                week,

            "N_rabbits":
                len(paired),

            "Baseline_mean":
                np.mean(x),

            "Comparison_mean":
                np.mean(y),

            "Mean_difference":
                mean_difference,

            "Difference_95CI_lower":
                diff_low,

            "Difference_95CI_upper":
                diff_high,

            "Rabbits_increased":
                n_increased,

            "Rabbits_decreased":
                n_decreased,

            "Rabbits_unchanged":
                n_unchanged,

            "Wilcoxon_W":
                W,

            "Raw_P":
                raw_p,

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
        (
            posthoc_df[
                "Feature"
            ] == feature
        )
        &
        (
            posthoc_df[
                "Raw_P"
            ].notna()
        )
    )

    p_values = (
        posthoc_df.loc[
            mask,
            "Raw_P"
        ]
    )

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

    long_df.to_excel(
        writer,
        sheet_name="Rabbit_data",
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

print(
    "\n========================================"
)

print(
    "Analysis completed"
)

print(
    "========================================"
)

print(
    "Output:",
    OUTPUT_PATH
)

print(
    "\nNumber of rabbits:",
    long_df[
        "Rabbit"
    ].nunique()
)

print(
    "Number of features:",
    long_df[
        "Feature"
    ].nunique()
)

print(
    "Number of weeks:",
    long_df[
        "Week"
    ].nunique()
)

print(
    "\nWeeks:",
    sorted(
        long_df[
            "Week"
        ].unique()
    )
)
