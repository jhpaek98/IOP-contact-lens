import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


file_path = "data.xlsx"
df = pd.read_excel(file_path)

df_numeric = df.select_dtypes(include=[np.number])
if "Unnamed: 0" in df_numeric.columns:
    df_numeric = df_numeric.drop(columns=["Unnamed: 0"])


scaler = MinMaxScaler()
df_norm = pd.DataFrame(scaler.fit_transform(df_numeric), columns=df_numeric.columns)

cluster1 = [col for col in df_norm.columns if (
        "AUC" in col or col in ["IOPini", "IOPmax", "IOPrec"]
)]

cluster2 = [col for col in df_norm.columns if (
        "Slope" in col or col in ["IOPchan", "CV", "SD"]
)]

cluster3 = ["Assymetry index", "T_50_dec", "CL", "IOPres"]

clusters = {
    "Cluster1": cluster1,
    "Cluster2": cluster2,
    "Cluster3": cluster3
}

results = {}

for name, features in clusters.items():
    features = [f for f in features if f in df_norm.columns]
    outside = [f for f in df_norm.columns if f not in features]

    SD = df_norm[features].std().mean()
    
    corr_in = df_norm[features].corr().values
    upper_in = corr_in[np.triu_indices_from(corr_in, k=1)]
    PCC_in = np.mean(np.abs(upper_in))

    corr_full = df_norm.corr()
    PCC_out_list = []
    for f in features:
        for o in outside:
            PCC_out_list.append(abs(corr_full.loc[f, o]))
    PCC_out = np.mean(PCC_out_list)

    CI = SD * PCC_in / PCC_out

    results[name] = {
        "SD": SD,
        "PCC_in": PCC_in,
        "PCC_out": PCC_out,
        "CI_score": CI
    }

results