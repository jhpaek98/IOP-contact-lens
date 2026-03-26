import pandas as pd
import numpy as np

file_path = "data.xlsx"
xls = pd.ExcelFile(file_path)

core_idx = [0, 1, 2, 6, 11, 12, 14]
window_size = 5

output_path = "DNB.xlsx"
writer = pd.ExcelWriter(output_path, engine="xlsxwriter")

for sheet in xls.sheet_names:
    df = pd.read_excel(xls, sheet_name=sheet)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")

    if df.shape[1] < max(core_idx) + 1:
        continue

    df_norm = (df - df.min()) / (df.max() - df.min())

    core_cols = df_norm.columns[core_idx]
    noncore_cols = [c for i, c in enumerate(df_norm.columns) if i not in core_idx]

    rows = []
    for i in range(len(df_norm) - window_size + 1):
        w = df_norm.iloc[i:i + window_size]

        SD = w[core_cols].std().mean()
        corr_core = w[core_cols].corr().values
        PCC = np.nanmean(np.abs(corr_core[np.triu_indices_from(corr_core, k=1)]))
        cross = [np.corrcoef(w[c], w[nc])[0, 1] for c in core_cols for nc in noncore_cols]
        PCCo = np.nanmean(np.abs(cross))
        CI = SD * PCC / PCCo if PCCo != 0 else np.nan

        rows.append([i + 1, SD, PCC, PCCo, CI])

    result = pd.DataFrame(rows,
                          columns=["Window_start",
                                   "SD_core",
                                   "PCC_core",
                                   "PCCo_core",
                                   "CI"])
    result.to_excel(writer, sheet_name=str(sheet)[:31], index=False)

writer.close()

output_path