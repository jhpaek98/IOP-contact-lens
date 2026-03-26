import pandas as pd
import numpy as np


file_path = "data.xlsx"
xls = pd.ExcelFile(file_path)

window_size = 5
core_cluster = [0, 1, 2, 6, 11, 12, 14]


def minmax(df):
    mn = df.min()
    mx = df.max()
    denom = (mx - mn).replace(0, np.nan)
    return ((df - mn) / denom).fillna(0)


output_path = "data.xlsx"
writer = pd.ExcelWriter(output_path, engine="xlsxwriter")

for sheet in ["sub1", "sub2", "sub3", "sub4", "sub5"]:
    df = pd.read_excel(xls, sheet_name=sheet)

    df_num = df.select_dtypes(include=[np.number]).iloc[:, :16].copy()
    df_num = df_num.dropna(axis=0, how="all")


    df_norm1 = minmax(df_num)
    df_norm2 = minmax(df_norm1)
    df_norm3 = minmax(df_norm2)

    if df_norm3.shape[1] != 16:
        print(f"{sheet}: Warning — feature count =", df_norm3.shape[1])

    core_cols = df_norm3.columns[core_cluster]
    noncore_cols = [c for c in df_norm3.columns if c not in core_cols]

    rows = []
    for t in range(len(df_norm3) - window_size + 1):
        w = df_norm3.iloc[t:t + window_size]

        SD = w[core_cols].std().mean()

        corr_core = w[core_cols].corr().values
        PCC = np.nanmean(np.abs(corr_core[np.triu_indices_from(corr_core, k=1)]))

        cross = []
        for c in core_cols:
            for nc in noncore_cols:
                cross.append(np.corrcoef(w[c], w[nc])[0, 1])
        PCCo = np.nanmean(np.abs(cross))

        CI = SD * PCC / PCCo if PCCo != 0 else np.nan

        rows.append([t + 1, SD, PCC, PCCo, CI])

    result_df = pd.DataFrame(
        rows,
        columns=["Window_start", "SD_reReNorm", "PCC_reReNorm", "PCCo_reReNorm", "CI_reReNorm"]
    )

    result_df.to_excel(writer, sheet_name=sheet, index=False)

writer.close()

output_path