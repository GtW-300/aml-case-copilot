import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

RAW = Path("data/raw/elliptic_bitcoin_dataset")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)
TRAIN_LAST_STEP = 34

features = pd.read_csv(RAW / "elliptic_txs_features.csv", header=None)
features = features.rename(columns={0: "txId", 1: "time_step"})
classes = pd.read_csv(RAW / "elliptic_txs_classes.csv")

df = features.merge(classes, on="txId")
df = df[df["class"].astype(str) != "unknown"].copy()
df["y"] = (df["class"].astype(str) == "1").astype(int)

feature_cols = [c for c in df.columns if c not in ("txId", "time_step", "class", "y")]
train = df[df["time_step"] <= TRAIN_LAST_STEP]
test = df[df["time_step"] > TRAIN_LAST_STEP]

pos_weight = (train["y"] == 0).sum() / (train["y"] == 1).sum()
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    scale_pos_weight=pos_weight,
    eval_metric="aucpr",
    random_state=42,
)
model.fit(train[feature_cols], train["y"])

proba = model.predict_proba(test[feature_cols])[:, 1]
pred = (proba >= 0.5).astype(int)

metrics = {
    "model": "xgboost_v1",
    "train_steps": f"1-{TRAIN_LAST_STEP}",
    "test_steps": f"{TRAIN_LAST_STEP + 1}-49",
    "precision": round(precision_score(test["y"], pred), 3),
    "recall": round(recall_score(test["y"], pred), 3),
    "f1": round(f1_score(test["y"], pred), 3),
    "pr_auc": round(average_precision_score(test["y"], proba), 3),
}
print(json.dumps(metrics, indent=2))

test = test.assign(pred=pred)
recall_by_step = (
    test[test["y"] == 1].groupby("time_step")["pred"].mean().round(2).to_dict()
)
print("\nRecall by test time step:")
for step, r in recall_by_step.items():
    print(f"  step {step}: {r}")

metrics["recall_by_step"] = {int(k): float(v) for k, v in recall_by_step.items()}
(OUT / "xgboost_v1_metrics.json").write_text(json.dumps(metrics, indent=2))
print("\nSaved reports/xgboost_v1_metrics.json")