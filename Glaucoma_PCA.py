import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import directed_hausdorff

file_path = "S17.xlsx"

xls = pd.ExcelFile(file_path)

subject_sheets = [s for s in xls.sheet_names if "sub" in s.lower()]

subjects_data = {
    sheet: pd.read_excel(file_path, sheet_name=sheet, header=None)
    for sheet in subject_sheets
}

def calculate_symmetric_hausdorff(traj_a, traj_b):

    dist_a_to_b = directed_hausdorff(traj_a, traj_b)[0]
    dist_b_to_a = directed_hausdorff(traj_b, traj_a)[0]
    return max(dist_a_to_b, dist_b_to_a)

def avg_every_5(df, target_rows=55, group_size=5):

    vals = (
        df.iloc[2:, 2:]
        .apply(pd.to_numeric, errors="coerce")
        .values
        .astype(float)
    )

    if np.isnan(vals).all():
        raise ValueError("No numeric feature data found in this sheet.")

    if vals.shape[0] < target_rows:
        pad_size = target_rows - vals.shape[0]
        vals = np.pad(vals, ((0, pad_size), (0, 0)), mode="edge")
    else:
        vals = vals[:target_rows]

    vals = pd.DataFrame(vals).interpolate(axis=0, limit_direction="both").values

    averaged = vals.reshape(target_rows // group_size, group_size, -1).mean(axis=1)

    return averaged

avg_list = []
subject_names = []

for sheet, df in subjects_data.items():
    averaged = avg_every_5(df)
    avg_list.append(averaged)
    subject_names.append(sheet)

feature_names = (
    subjects_data[subject_names[0]]
    .iloc[1, 2:]
    .astype(str)
    .values
)

X_all = np.vstack(avg_list)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_all)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("\n--- PCA Explained Variance Ratio ---")
print(f"PC1: {pca.explained_variance_ratio_[0]:.4f}")
print(f"PC2: {pca.explained_variance_ratio_[1]:.4f}")
print(f"PC1 + PC2: {pca.explained_variance_ratio_[:2].sum():.4f}")

loadings = pd.DataFrame(
    pca.components_.T,
    index=feature_names,
    columns=["PC1_loading", "PC2_loading"]
)

loadings["PC1_abs"] = loadings["PC1_loading"].abs()
loadings["PC2_abs"] = loadings["PC2_loading"].abs()

print("\n--- Top contributing features to PC1 ---")
print(
    loadings
    .sort_values("PC1_abs", ascending=False)
    [["PC1_loading", "PC1_abs"]]
    .head(10)
)

print("\n--- Top contributing features to PC2 ---")
print(
    loadings
    .sort_values("PC2_abs", ascending=False)
    [["PC2_loading", "PC2_abs"]]
    .head(10)
)

loadings.sort_values("PC1_abs", ascending=False).to_excel(
    "rabbit_glaucoma_PCA_loadings.xlsx"
)

trajectories = {}

start_idx = 0
for name in subject_names:
    trajectories[name] = X_pca[start_idx:start_idx + 11]
    start_idx += 11

hd_results = []

print("\n--- Pairwise Hausdorff Distances between Subject Trajectories ---")

for i in range(len(subject_names)):
    for j in range(i + 1, len(subject_names)):
        name1 = subject_names[i]
        name2 = subject_names[j]

        dist = calculate_symmetric_hausdorff(
            trajectories[name1],
            trajectories[name2]
        )

        hd_results.append(dist)

        print(f"Distance ({name1} <-> {name2}): {dist:.4f}")

mean_hd = np.mean(hd_results) if len(hd_results) > 0 else np.nan

print(f"\nMean Hausdorff Distance: {mean_hd:.4f}")

plt.figure(figsize=(7, 7))

for name in subject_names:
    coords = trajectories[name]

    plt.plot(
        coords[:, 0],
        coords[:, 1],
        marker="o",
        alpha=0.7,
        label=name
    )

    plt.scatter(
        coords[0, 0],
        coords[0, 1],
        s=100,
        edgecolors="black",
        zorder=5,
        label=None
    )

    plt.scatter(
        coords[-1, 0],
        coords[-1, 1],
        s=100,
        marker="X",
        edgecolors="black",
        zorder=5,
        label=None
    )

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"PCA Trajectories of Time-series Features\nMean HD: {mean_hd:.2f}")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()

plt.savefig(
    "rabbit_glaucoma_trajectory_with_HD.svg",
    format="svg"
)

plt.show()
