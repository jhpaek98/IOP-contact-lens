import os, pandas as pd, numpy as np
from sklearn.decomposition import PCA
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
from pathlib import Path

file_path = "data.xlsx"
tasks = ['Neck Flexion', 'Neck Extension', 'Body Supine', 'Body prone', 'Tablet']
groups = ['N', 'M', 'G', 'G+M']

svg_paths = {}
rows_out = []


def safe_savefig(path):
    path = str(path)
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass
    plt.savefig(path, format="svg")


for g in groups:
    df = pd.read_excel(file_path, sheet_name=g)
    df['task'] = df['task'].ffill()
    features = df['feature'].unique()

    subject_mats = {}
    for subj in range(1, 11):
        col = f"sub {subj}"
        mats = []
        for tsk in tasks:
            subdf = df[df['task'] == tsk].set_index('feature')
            subdf = subdf.loc[features]
            mats.append(subdf[col].values)
        subject_mats[subj] = np.vstack(mats)  # (5,16)

    all_rows = np.vstack(list(subject_mats.values()))  # (50,16)
    mean = all_rows.mean(axis=0, keepdims=True)
    std = all_rows.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    all_rows_norm = (all_rows - mean) / std

    pca = PCA(n_components=2, random_state=0)
    emb = pca.fit_transform(all_rows_norm)  # (50,2)

    # coordinates
    idx = 0
    for subj in range(1, 11):
        pts = emb[idx:idx + len(tasks), :]
        idx += len(tasks)
        for i, tsk in enumerate(tasks):
            rows_out.append({
                "Group": g,
                "Subject": f"Sub {subj}",
                "Task_order": i + 1,
                "Task": tsk,
                "PC1": float(pts[i, 0]),
                "PC2": float(pts[i, 1]),
            })

    # plot
    plt.figure(figsize=(7, 6))
    cmap = plt.get_cmap('tab10')
    idx = 0
    t = np.arange(len(tasks))
    t_smooth = np.linspace(t.min(), t.max(), 150)
    first_pts, last_pts = [], []

    for subj in range(1, 11):
        pts = emb[idx:idx + len(tasks), :]
        idx += len(tasks)
        spl_x = make_interp_spline(t, pts[:, 0], k=3)
        spl_y = make_interp_spline(t, pts[:, 1], k=3)
        x_smooth = spl_x(t_smooth)
        y_smooth = spl_y(t_smooth)

        color = cmap((subj - 1) % 10)
        label = f"Sub {subj}"
        plt.plot(x_smooth, y_smooth, color=color, linewidth=1.8, alpha=0.8, label=label, zorder=1)
        plt.scatter(pts[:, 0], pts[:, 1], s=260, facecolors='white', edgecolors=color,
                    linewidths=2.2, zorder=2)
        first_pts.append(pts[0])
        last_pts.append(pts[-1])

    first_mean = np.mean(first_pts, axis=0)
    last_mean = np.mean(last_pts, axis=0)
    plt.text(first_mean[0], first_mean[1], "F", fontsize=13, fontweight='bold',
             ha='center', va='center',
             bbox=dict(boxstyle="round,pad=0.25", fc='white', ec='black', lw=1.1),
             zorder=3)
    plt.text(last_mean[0], last_mean[1], "T", fontsize=13, fontweight='bold',
             ha='center', va='center',
             bbox=dict(boxstyle="round,pad=0.25", fc='white', ec='black', lw=1.1),
             zorder=3)

    plt.title(f"PCA task trajectories ({g}) - normalized", fontsize=14)
    plt.xlabel("PC1", fontsize=12)
    plt.ylabel("PC2", fontsize=12)
    plt.axhline(0, color='gray', linewidth=0.5)
    plt.axvline(0, color='gray', linewidth=0.5)
    plt.legend(title="Subjects", loc='center left', bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()

    out_path = Path(f"PCA_paths_5tasks_{g}_norm_bigCircles_fullLegend_FT_v3.svg")
    safe_savefig(out_path)
    plt.close()
    svg_paths[g] = str(out_path)

coords_df = pd.DataFrame(rows_out).sort_values(["Group", "Subject", "Task_order"]).reset_index(drop=True)

excel_out = "out_file.xlsx"
csv_out = "out_file.csv"

for p in [excel_out, csv_out]:
    try:
        if os.path.exists(p):
            os.remove(p)
    except Exception:
        pass

with pd.ExcelWriter(excel_out, engine="openpyxl") as writer:
    coords_df.to_excel(writer, sheet_name="All", index=False)
    for g in groups:
        coords_df[coords_df["Group"] == g].to_excel(writer, sheet_name=g, index=False)

coords_df.to_csv(csv_out, index=False)

from caas_jupyter_tools import display_dataframe_to_user

display_dataframe_to_user("PCA task coordinates (PC1/PC2)", coords_df.head(30))

svg_paths, excel_out, csv_out