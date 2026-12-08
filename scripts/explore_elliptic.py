from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RAW = Path("data/raw/elliptic_bitcoin_dataset")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

features = pd.read_csv(RAW / "elliptic_txs_features.csv", header=None)
classes = pd.read_csv(RAW / "elliptic_txs_classes.csv")
edges = pd.read_csv(RAW / "elliptic_txs_edgelist.csv")

features = features.rename(columns={0: "txId", 1: "time_step"})
df = features[["txId", "time_step"]].merge(classes, on="txId")
df["label"] = df["class"].astype(str).map({"1": "illicit", "2": "licit"}).fillna("unknown")

print("Transactions:", len(df))
print("Edges:", len(edges))
print("Features per transaction:", features.shape[1] - 2)
print()
print(df["label"].value_counts())

labeled = df[df["label"] != "unknown"]
print()
print(f"Illicit share of labeled: {(labeled['label'] == 'illicit').mean():.1%}")

by_step = labeled.groupby("time_step")["label"].apply(lambda s: (s == "illicit").mean())
by_step.plot(title="Illicit share by time step")
plt.xlabel("Time step")
plt.ylabel("Illicit share")
plt.savefig(OUT / "illicit_by_time_step.png", dpi=120, bbox_inches="tight")
print("Saved reports/illicit_by_time_step.png")