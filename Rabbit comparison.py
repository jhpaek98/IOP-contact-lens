# 4m

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

path = "data.xlsx"  

df_g = pd.read_excel(path, sheet_name="Glaucoma model")
df_m = pd.read_excel(path, sheet_name="Myopia model")


df_g["group"] = df_g.iloc[:, 0].astype(str).str.strip().str.lower()
df_m["group"] = df_m.iloc[:, 0].astype(str).str.strip().str.lower()


features = [
    "IOPmax", "IOPini", "IOPrec", "Slopeinc", "Slopedec",
    "Asymmetry index", "AUC", "CL", "IOPchan", "SD", "CV",
    "AUCinc", "AUCdec", "IOPres", "AUCabove", "T_50_dec"
]

def compute_z(df: pd.DataFrame, disease_label: str, feature_cols: list[str]) -> pd.Series:
    normal = df[df["group"] == "normal"][feature_cols].apply(pd.to_numeric, errors="coerce")
    disease = df[df["group"] == disease_label][feature_cols].apply(pd.to_numeric, errors="coerce")

    mu_n = normal.mean()
    sd_n = normal.std(ddof=1).replace(0, np.nan)
    mu_d = disease.mean()

    z = (mu_d - mu_n) / sd_n
    return z


z_g = compute_z(df_g, "glaucoma", features)
z_m = compute_z(df_m, "myopia", features)


abs_z_g = z_g.abs()
abs_z_m = z_m.abs()

rank_g = abs_z_g.rank(ascending=False, method="min").astype(int)
rank_m = abs_z_m.rank(ascending=False, method="min").astype(int)

delta_z = z_g - z_m
abs_delta_z = delta_z.abs()
rank_abs_delta_z = abs_delta_z.rank(ascending=False, method="min").astype(int)


comparison = pd.DataFrame({
    "feature": features,
    "z_glaucoma": z_g.values,
    "|z|_glaucoma": abs_z_g.values,
    "rank_|z|_glaucoma": rank_g.values,
    "z_myopia": z_m.values,
    "|z|_myopia": abs_z_m.values,
    "rank_|z|_myopia": rank_m.values,
    "delta_z_(g-m)": delta_z.values,
    "|delta_z|": abs_delta_z.values,
    "rank_|delta_z|": rank_abs_delta_z.values,
})


comparison_sorted_g = comparison.sort_values("|z|_glaucoma", ascending=False)
comparison_sorted_m = comparison.sort_values("|z|_myopia", ascending=False)
comparison_sorted_diff = comparison.sort_values("|delta_z|", ascending=False)

print("=== Glaucoma 기준 정렬 ===")
print(comparison_sorted_g.round(4))
print("\n=== Myopia 기준 정렬 ===")
print(comparison_sorted_m.round(4))
print("\n=== |Δz| 기준 정렬 ===")
print(comparison_sorted_diff.round(4))


z_g_norm = abs_z_g / np.nanmax(abs_z_g.values)
z_m_norm = abs_z_m / np.nanmax(abs_z_m.values)


def radar_single(values: pd.Series, labels: list[str], title: str, save_path: str | None = None):
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    vals = values.values.tolist()
    vals += vals[:1]

    fig = plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)

    ax.plot(angles, vals, linewidth=2)
    ax.fill(angles, vals, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(True)
    ax.set_title(title)

    if save_path:
        fig.savefig(save_path, format="svg", bbox_inches="tight")
    plt.show()
    plt.close(fig)


def radar_overlay(values1: pd.Series, values2: pd.Series, labels: list[str],
                  label1: str, label2: str, title: str, save_path: str | None = None):
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    vals1 = values1.values.tolist() + values1.values.tolist()[:1]
    vals2 = values2.values.tolist() + values2.values.tolist()[:1]

    fig = plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)

    ax.plot(angles, vals1, linewidth=2, label=label1)
    ax.fill(angles, vals1, alpha=0.12)

    ax.plot(angles, vals2, linewidth=2, linestyle="--", label=label2)
    ax.fill(angles, vals2, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(True)
    ax.set_title(title)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    if save_path:
        fig.savefig(save_path, format="svg", bbox_inches="tight")
    plt.show()
    plt.close(fig)

radar_single(
    z_g_norm,
    features,
    "Glaucoma (|z| vs Normal, normalized max=1)",
    save_path="glaucoma_z_abs_norm.svg"
)

radar_single(
    z_m_norm,
    features,
    "Myopia (|z| vs Normal, normalized max=1)",
    save_path="myopia_z_abs_norm.svg"
)

radar_overlay(
    z_g_norm,
    z_m_norm,
    features,
    "Glaucoma",
    "Myopia",
    "Glaucoma vs Myopia (|z| vs Normal, normalized max=1)",
    save_path="glaucoma_myopia_z_abs_norm.svg"
)

max_rank = len(features)
val_g = (max_rank - rank_g) / (max_rank - 1)
val_m = (max_rank - rank_m) / (max_rank - 1)

heat = np.vstack([val_g.values, val_m.values])

cmap = LinearSegmentedColormap.from_list("blue_yellow", ["blue", "yellow"])

fig = plt.figure(figsize=(10, 3))
ax = plt.subplot(111)

im = ax.imshow(heat, aspect="auto", cmap=cmap, vmin=0, vmax=1)

ax.set_yticks([0, 1])
ax.set_yticklabels(["Glaucoma", "Myopia"])

ax.set_xticks(range(len(features)))
ax.set_xticklabels(features, rotation=45, ha="right", fontsize=8)

for i in range(2):
    for j in range(len(features)):
        rank_value = int(rank_g.values[j]) if i == 0 else int(rank_m.values[j])
        ax.text(j, i, str(rank_value), ha="center", va="center", fontsize=7, color="black")

fig.colorbar(im, ax=ax, label="Normalized rank (yellow=1st, blue=16th)")
ax.set_title("Feature rank by |z| vs Normal (1=largest, 16=smallest)")

fig.savefig("feature_rank_heatmap_z_abs.svg", format="svg", bbox_inches="tight")
plt.show()
plt.close(fig)


top5_g = comparison.sort_values("|z|_glaucoma", ascending=False).head(5)[
    ["feature", "z_glaucoma", "|z|_glaucoma", "rank_|z|_glaucoma"]
]

top5_m = comparison.sort_values("|z|_myopia", ascending=False).head(5)[
    ["feature", "z_myopia", "|z|_myopia", "rank_|z|_myopia"]
]

top5_diff = comparison.sort_values("|delta_z|", ascending=False).head(5)[
    ["feature", "delta_z_(g-m)", "|delta_z|", "rank_|delta_z|"]
]

with pd.ExcelWriter("zscore_comparison_myopia_glaucoma.xlsx", engine="openpyxl") as writer:
    comparison.to_excel(writer, index=False, sheet_name="zscore_compare")
    top5_g.to_excel(writer, index=False, sheet_name="top5_glaucoma")
    top5_m.to_excel(writer, index=False, sheet_name="top5_myopia")
    top5_diff.to_excel(writer, index=False, sheet_name="top5_diff")

print("\nsaved:")
print("- glaucoma_z_abs_norm.svg")
print("- myopia_z_abs_norm.svg")
print("- glaucoma_myopia_z_abs_norm.svg")
print("- feature_rank_heatmap_z_abs.svg")
print("- zscore_comparison_myopia_glaucoma.xlsx")