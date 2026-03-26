import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import f_classif
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score


file_path = "data.xlsx"
df = pd.read_excel(file_path, sheet_name="Sheet1")

df["task"] = df["task"].ffill()
df["feature"] = df["feature"].astype(str)
df["feat_key"] = df["task"].astype(str) + "__" + df["feature"].astype(str)

sub_cols = [c for c in df.columns if str(c).startswith("sub")]
wide = df.set_index("feat_key")[sub_cols]

X_all = wide.T.apply(pd.to_numeric, errors="coerce")
X_all = X_all.fillna(X_all.mean(axis=0))

def make_labels(subject_names):
    y = []
    for s in subject_names:
        idx = int("".join(ch for ch in str(s) if ch.isdigit()))
        if 1 <= idx <= 10: y.append(0)
        elif 11 <= idx <= 20: y.append(1)
        elif 21 <= idx <= 30: y.append(2)
        elif 31 <= idx <= 40: y.append(3)
    return np.array(y)

y = make_labels(X_all.index)
X_df = X_all.copy()


F, _ = f_classif(X_df.values, y)
scores = pd.Series(F, index=X_df.columns).sort_values(ascending=False)
top20 = scores.head(20).index.tolist()

X = X_df[top20].values


C, gamma = 20, 1

def make_model():
    return Pipeline([
        ("scaler", RobustScaler()),
        ("pca", PCA(n_components=5)),
        ("svm", SVC(kernel="rbf", C=C, gamma=gamma, probability=True))
    ])



cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
all_importances = []

for tr, te in cv.split(X, y):
    model = make_model()
    model.fit(X[tr], y[tr])
    perm = permutation_importance(model, X[te], y[te],
                                  n_repeats=30,
                                  random_state=42)
    all_importances.append(perm.importances_mean)

mean_importance = np.mean(all_importances, axis=0)
cv_importance = pd.Series(mean_importance, index=top20)\
                   .sort_values(ascending=False)

print("\n🔹 CV Permutation Top 5")
print(cv_importance.head(5))

plt.figure(figsize=(6,4))
plt.barh(cv_importance.head(5).index[::-1],
         cv_importance.head(5).values[::-1])
plt.title("CV-based Permutation Importance (Top5)")
plt.tight_layout()
plt.savefig("CV_permutation_top5.svg")
plt.close()
