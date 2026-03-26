import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

file_path = "data.xlsx"
xls = pd.ExcelFile(file_path)
sheet_names = xls.sheet_names

subs = sheet_names[:7] if len(sheet_names) >= 7 else sheet_names

def avg_every_2(mat):
    T, F = mat.shape
    T_trim = (T // 2) * 2
    mat = mat[:T_trim, :]
    return mat.reshape(T_trim // 2, 2, F).mean(axis=1)

dfs = {}
feat_sets = []
for s in subs:
    df = pd.read_excel(file_path, sheet_name=s).dropna(axis=0, how="all").dropna(axis=1, how="all")
    dfs[s] = df
    feat_cols = [c for c in df.columns[1:] if not str(c).startswith("Unnamed")]
    feat_sets.append(set(feat_cols))

common_feats = sorted(list(set.intersection(*feat_sets)))
if len(common_feats) == 0:
    raise ValueError("No common feature columns across the 7 sheets.")

avg_by_sub = {}
counts = {}
for s in subs:
    mat = dfs[s][common_feats].apply(pd.to_numeric, errors="coerce").values.astype(float)  # (T,F)
    avg = avg_every_2(mat)
    avg_by_sub[s] = avg
    counts[s] = avg.shape[0]

print("Sheets used:", subs)
print("Averaged timepoints per subject:", counts)


X_all = np.vstack([avg_by_sub[s] for s in subs])
X_all = SimpleImputer(strategy="mean").fit_transform(X_all)
X_scaled = StandardScaler().fit_transform(X_all)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

rows = []
pca_by_sub = {}
start = 0
for s in subs:
    L = avg_by_sub[s].shape[0]
    coords = X_pca[start:start+L]
    start += L
    pca_by_sub[s] = coords
    for t in range(L):
        rows.append({
            "subject": s,
            "time_index": t+1,
            "PC1": float(coords[t,0]),
            "PC2": float(coords[t,1]),
            "stage": "Normal" if t==0 else ("Myopia" if t==L-1 else "")
        })

coords_df = pd.DataFrame(rows)

csv_path = "pca_myopia_avg2_10points_7subs_coordinates.csv"
xlsx_path = "pca_myopia_avg2_10points_7subs_coordinates.xlsx"
coords_df.to_csv(csv_path, index=False)
coords_df.to_excel(xlsx_path, index=False)

plt.figure(figsize=(6.7, 7.0))
for s in subs:
    c = pca_by_sub[s]
    plt.plot(c[:,0], c[:,1], marker='o', label=s)
    plt.scatter(c[0,0], c[0,1], s=110, edgecolors='black', facecolors='blue', zorder=5)
    plt.text(c[0,0], c[0,1], " Normal", fontsize=9)
    plt.scatter(c[-1,0], c[-1,1], s=110, edgecolors='black', facecolors='red', zorder=5)
    plt.text(c[-1,0], c[-1,1], " Myopia", fontsize=9)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Trajectories — Myopia (avg every 2 → 10 points) | 7 subjects")
plt.ylim(top=5.9)
plt.legend()
plt.tight_layout()

svg_path = "pca_myopia_avg2_10points_7subs_top5_9.svg"
plt.savefig(svg_path, format="svg")
plt.close()

print("Explained variance ratio (PC1, PC2):", pca.explained_variance_ratio_)
(svg_path, csv_path, xlsx_path)