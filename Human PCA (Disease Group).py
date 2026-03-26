import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from openpyxl import Workbook

EXCEL_PATH = "data.xlsx"
SVG_POSTURE = "PCA_posture_64features.svg"
SVG_TABLET  = "PCA_tablet_16features.svg"
XLSX_OUT    = "PCA_results_posture64_tablet16.xlsx"

def natural_key(s):
    m = re.search(r"(\d+)", str(s))
    return int(m.group(1)) if m else 10**9

def mean_pairwise(points):
    if len(points) < 2:
        return np.nan
    d = []
    for i, j in combinations(range(len(points)), 2):
        d.append(np.linalg.norm(points[i] - points[j]))
    return float(np.mean(d))

def mean_cross(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    d = []
    for i in a:
        for j in b:
            d.append(np.linalg.norm(i - j))
    return float(np.mean(d))

df = pd.read_excel(EXCEL_PATH)
df["task"] = df["task"].ffill()

subject_cols = sorted([c for c in df.columns if str(c).lower().startswith("sub")], key=natural_key)
subjects = subject_cols.copy()


group_map = {}
for s in subjects:
    idx = natural_key(s)
    if 1 <= idx <= 10:
        group_map[s] = "Normal"
    elif 11 <= idx <= 20:
        group_map[s] = "Myopia"
    elif 21 <= idx <= 30:
        group_map[s] = "Glaucoma"
    else:
        group_map[s] = "Glaucoma+Myopia"


POSTURE_TASKS = ["Neck Flexion", "Neck Extension", "Body Supine", "Body prone"]
TABLET_TASK = "Tablet"

feature_order = df[df["task"] == POSTURE_TASKS[0]]["feature"].tolist()

def build_matrix(tasks):
    blocks = []
    for t in tasks:
        subdf = df[df["task"] == t].copy()
        subdf["feature"] = pd.Categorical(subdf["feature"], categories=feature_order, ordered=True)
        subdf = subdf.sort_values("feature")
        blocks.append(subdf[subject_cols].to_numpy())
    X = np.vstack(blocks).T
    return X

X_posture = build_matrix(POSTURE_TASKS)
X_tablet  = build_matrix([TABLET_TASK])


def run_pca(X, svg_path, title):
    scaler = StandardScaler()
    Xz = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    Z = pca.fit_transform(Xz)
    evr = pca.explained_variance_ratio_


    coord = pd.DataFrame({
        "subject": subjects,
        "group": [group_map[s] for s in subjects],
        "PC1": Z[:,0],
        "PC2": Z[:,1]
    })


    plt.figure()
    for g in coord["group"].unique():
        sub = coord[coord["group"] == g]
        plt.scatter(sub["PC1"], sub["PC2"], label=g)
    plt.xlabel(f"PC1 ({evr[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(svg_path, format="svg")
    plt.close()


    normal_pts = coord[coord["group"]=="Normal"][["PC1","PC2"]].to_numpy()
    baseline = mean_pairwise(normal_pts)

    within = []
    between = []

    groups = coord["group"].unique()
    for g in groups:
        pts = coord[coord["group"]==g][["PC1","PC2"]].to_numpy()
        md = mean_pairwise(pts)
        within.append([g, md, md/baseline])

    for g1, g2 in combinations(groups,2):
        p1 = coord[coord["group"]==g1][["PC1","PC2"]].to_numpy()
        p2 = coord[coord["group"]==g2][["PC1","PC2"]].to_numpy()
        md = mean_cross(p1,p2)
        between.append([g1,g2,md,md/baseline])

    within_df = pd.DataFrame(within, columns=["group","mean_pairwise","relative_to_normal"])
    between_df = pd.DataFrame(between, columns=["groupA","groupB","mean_cross","relative_to_normal"])

    return coord, within_df, between_df

coord_post, within_post, between_post = run_pca(
    X_posture, SVG_POSTURE,
    "PCA of Posture (64 Features)"
)

coord_tab, within_tab, between_tab = run_pca(
    X_tablet, SVG_TABLET,
    "PCA of Tablet (16 Features)"
)


with pd.ExcelWriter(XLSX_OUT) as writer:
    coord_post.to_excel(writer, sheet_name="Posture_coords", index=False)
    within_post.to_excel(writer, sheet_name="Posture_within", index=False)
    between_post.to_excel(writer, sheet_name="Posture_between", index=False)

    coord_tab.to_excel(writer, sheet_name="Tablet_coords", index=False)
    within_tab.to_excel(writer, sheet_name="Tablet_within", index=False)
    between_tab.to_excel(writer, sheet_name="Tablet_between", index=False)

SVG_POSTURE, SVG_TABLET, XLSX_OUT