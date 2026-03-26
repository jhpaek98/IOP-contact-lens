import numpy as np
import shap
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler
import pandas as pd
import seaborn as sns  # (기존에 있었으니 유지, 실제로는 안 씀)
from sklearn.model_selection import KFold

X = []

y = []


feature_names = ['IOPmax', 'IOPini', 'IOPrec', 'Slopeinc', 'Slopedec', 'Assymetry', 'AUC', 'CL', 'IOPchan', 'SD', 'CV', 'AUCinc', 'AUCdec', 'IOPres', 'AUCabove', 'T_50_dec']


X = np.array(X, dtype=float)
y = np.array(y, dtype=float)

row_id = np.arange(len(X))

z_scores = np.abs(zscore(X))
mask = (z_scores < 2.5).all(axis=1)
X = X[mask]
y = y[mask]
row_id = row_id[mask]

X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X, y, row_id, test_size=0.2, random_state=1253
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
X_all_scaled   = scaler.transform(X)
y_all = y
id_all = row_id

base_params = dict(
    n_estimators=500,
    max_depth=3,
    learning_rate=0.025,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=4321
)

model_real = XGBRegressor(**base_params)
model_real.fit(X_all_scaled, y_all)

y_pred_real = model_real.predict(X_test_scaled)

rmse_real = np.sqrt(mean_squared_error(y_test, y_pred_real))
print(f"[REAL] RMSE = {rmse_real:.4f}")

rng = np.random.RandomState(2025)
y_perm_all = rng.permutation(y_all)

model_perm = XGBRegressor(**{**base_params, "random_state": base_params["random_state"] + 999})
model_perm.fit(X_all_scaled, y_perm_all)

y_pred_perm = model_perm.predict(X_test_scaled)

rmse_perm = np.sqrt(mean_squared_error(y_test, y_pred_real))
print(f"[PERMUTED] RMSE = {rmse_perm:.4f}")


fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)

xmin, xmax = -1, 10
line = np.linspace(xmin, xmax, 200)

axes[0].scatter(y_test, y_pred_real, alpha=0.7)
axes[0].plot(line, line, '--', color='red')
axes[0].set_title(f"Real\nRMSE={rmse_real:.3f}")
axes[0].set_xlabel("Actual")
axes[0].set_ylabel("Predicted")

axes[1].scatter(y_test, y_pred_perm, alpha=0.7)
axes[1].plot(line, line, '--', color='red')
axes[1].set_title(f"Permuted\nRMSE={rmse_perm:.3f}")
axes[1].set_xlabel("Actual")

plt.tight_layout()
plt.show()

explainer = shap.TreeExplainer(model_real)
shap_values_test = explainer.shap_values(X_test_scaled)


shap.summary_plot(shap_values_test, X_test_scaled, feature_names=feature_names)


shap.summary_plot(
    shap_values_test, X_test_scaled,
    feature_names=feature_names,
    plot_type="bar"
)

imp_real = np.mean(np.abs(shap_values_test), axis=0)
order = np.argsort(imp_real)[::-1]

feat_ordered = [feature_names[i] for i in order]
real_ordered = imp_real[order]

plt.figure(figsize=(6, 6))
ypos = np.arange(len(feat_ordered))
plt.barh(ypos, real_ordered)
plt.yticks(ypos, feat_ordered)
plt.gca().invert_yaxis()
plt.xlabel("mean(|SHAP|) on X_test_scaled")
plt.title("Real SHAP importance (fixed X_test_scaled)")
plt.tight_layout()
plt.show()


def shap_importance_on_Xtest_scaled(model, X_test_scaled_):
    expl = shap.TreeExplainer(model)
    sv = expl.shap_values(X_test_scaled_)
    return np.mean(np.abs(sv), axis=0)

n_perm = 50
rng = np.random.RandomState(2026)

perm_imps = []
for i in range(n_perm):
    y_perm = rng.permutation(y_all)
    m = XGBRegressor(**{**base_params, "random_state": 5000 + i})
    m.fit(X_all_scaled, y_perm)
    perm_imps.append(shap_importance_on_Xtest_scaled(m, X_test_scaled))

perm_imps = np.array(perm_imps)
perm_mean = perm_imps.mean(axis=0)[order]
perm_std  = perm_imps.std(axis=0, ddof=1)[order]


kf = KFold(n_splits=5, shuffle=True, random_state=777)

cv_imps = []
for fold, (tr_idx, _) in enumerate(kf.split(X_all_scaled), start=1):
    m = XGBRegressor(**{**base_params, "random_state": 6000 + fold})
    m.fit(X_all_scaled[tr_idx], y_all[tr_idx])
    cv_imps.append(shap_importance_on_Xtest_scaled(m, X_test_scaled))

cv_imps = np.array(cv_imps)
cv_mean = cv_imps.mean(axis=0)[order]
cv_std  = cv_imps.std(axis=0, ddof=1)[order]

fig, axes = plt.subplots(1, 3, figsize=(14, 6), sharey=True)
ypos = np.arange(len(feat_ordered))

axes[0].barh(ypos, real_ordered)
axes[0].set_title("Real")
axes[0].set_yticks(ypos)
axes[0].set_yticklabels(feat_ordered)
axes[0].invert_yaxis()

axes[1].barh(ypos, perm_mean, xerr=perm_std, capsize=3)
axes[1].set_title("Permuted")

axes[2].barh(ypos, cv_mean, xerr=cv_std, capsize=3)
axes[2].set_title("5-fold CV")

plt.tight_layout()
plt.show()


top_k = 8
print("\nTop features (order fixed by Real SHAP):")
for i in range(min(top_k, len(feat_ordered))):
    print(
        f"{i+1:>2d}. {feat_ordered[i]:>7s} | "
        f"Real={real_ordered[i]:.4f}, "
        f"Perm={perm_mean[i]:.4f}±{perm_std[i]:.4f}, "
        f"CV={cv_mean[i]:.4f}±{cv_std[i]:.4f}"
    )


out_xlsx = "shap_export.xlsx"


df_test_points = pd.DataFrame({
    "orig_row_id": id_test, 
    "test_row_id": np.arange(len(y_test)),
    "actual": y_test,
    "pred_real": y_pred_real,
    "residual": (y_test - y_pred_real),
})

y_pred_all = model_real.predict(X_all_scaled)
df_all_points = pd.DataFrame({
    "orig_row_id": id_all,
    "row_id_after_outlier": np.arange(len(y_all)),
    "actual": y_all,
    "pred_real": y_pred_all,
    "residual": (y_all - y_pred_all),
})


df_shap_test = pd.DataFrame(shap_values_test, columns=feature_names)
df_shap_test.insert(0, "orig_row_id", id_test)
df_shap_test.insert(1, "actual", y_test)
df_shap_test.insert(2, "pred_real", y_pred_real)


df_mean_abs_shap_test = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap_test": np.mean(np.abs(shap_values_test), axis=0)
}).sort_values("mean_abs_shap_test", ascending=False).reset_index(drop=True)


df_order = pd.DataFrame({
    "rank": np.arange(1, len(feat_ordered) + 1),
    "feature": feat_ordered,
    "real_mean_abs_shap": real_ordered,
    "perm_mean_abs_shap": perm_mean,
    "perm_std": perm_std,
    "cv_mean_abs_shap": cv_mean,
    "cv_std": cv_std
})

with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
    df_test_points.to_excel(writer, sheet_name="test_points", index=False)
    df_all_points.to_excel(writer, sheet_name="all_points", index=False)
    df_shap_test.to_excel(writer, sheet_name="shap_test", index=False)
    df_mean_abs_shap_test.to_excel(writer, sheet_name="mean_abs_shap_test", index=False)
    df_order.to_excel(writer, sheet_name="order_real_perm_cv", index=False)

print(f"\n[OK] Saved Excel: {out_xlsx}")