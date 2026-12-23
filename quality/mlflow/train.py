import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "backend" / "data"
MODELS = ROOT / "backend" / "models"
OUTPUT = ROOT / "qa-out" / "mlflow"

OUTPUT.mkdir(parents=True, exist_ok=True)

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "NARSA-Intent-Classification"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT)

metadata = json.loads((MODELS / "classifier_metadata.json").read_text(encoding="utf-8"))

train = pd.read_csv(DATA / "train.csv")

X = np.load(
    MODELS / "train_embeddings.npy",
    allow_pickle=False,
)

encoder = LabelEncoder()
y = encoder.fit_transform(train["intent"].str.strip())

assert X.shape == (12000, 384)
assert len(X) == len(y)
assert len(encoder.classes_) == 60
assert list(encoder.classes_) == metadata["classes"]
assert np.isfinite(X).all()

indices = np.arange(len(y))

train_idx, val_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

texts = train["text"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

overlap = set(texts.iloc[train_idx]) & set(texts.iloc[val_idx])

if overlap:
    raise ValueError("Textes identiques entre entrainement et validation.")

X_train = X[train_idx]
X_val = X[val_idx]
y_train = y[train_idx]
y_val = y[val_idx]

batch_id = uuid4().hex[:12]

print("Experiment :", EXPERIMENT)
print("Batch ID :", batch_id)
print("Train :", X_train.shape)
print("Validation :", X_val.shape)
print("Intentions :", len(encoder.classes_))

results = []

for c in [0.1, 1.0, 3.0, 10.0]:

    run_name = f"LR-C{c:g}"

    with mlflow.start_run(run_name=run_name) as run:

        mlflow.set_tags(
            {
                "batch_id": batch_id,
                "phase": "validation",
            }
        )

        model = LogisticRegression(
            C=c,
            solver="lbfgs",
            max_iter=2000,
            random_state=42,
        )

        mlflow.log_params(
            {
                "algorithm": "LogisticRegression",
                "C": c,
                "solver": "lbfgs",
                "max_iter": 2000,
                "random_state": 42,
                "embedding_model": metadata["model_name"],
                "embedding_dimension": 384,
                "num_intents": 60,
                "train_samples": len(y_train),
                "validation_samples": len(y_val),
                "train_csv_sha256": hashlib.sha256(
                    (DATA / "train.csv").read_bytes()
                ).hexdigest(),
            }
        )

        start = time.perf_counter()

        with threadpool_limits(limits=4):
            model.fit(X_train, y_train)

        training_time = time.perf_counter() - start

        start = time.perf_counter()
        predictions = model.predict(X_val)
        prediction_time = time.perf_counter() - start

        metrics = {
            "accuracy": accuracy_score(y_val, predictions),
            "precision_macro": precision_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "recall_macro": recall_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "f1_macro": f1_score(
                y_val,
                predictions,
                average="macro",
            ),
            "training_time_s": training_time,
            "prediction_time_ms": (prediction_time * 1000 / len(y_val)),
        }

        mlflow.log_metrics(metrics)

        fig, ax = plt.subplots(figsize=(18, 16))

        ConfusionMatrixDisplay.from_predictions(
            y_val,
            predictions,
            labels=np.arange(len(encoder.classes_)),
            display_labels=encoder.classes_,
            xticks_rotation=90,
            include_values=False,
            cmap="Blues",
            ax=ax,
        )

        ax.set_title(f"NARSA - {run_name}")
        fig.tight_layout()

        confusion_path = OUTPUT / f"confusion_{run_name}.png"

        fig.savefig(confusion_path, dpi=150)
        plt.close(fig)

        mlflow.log_artifact(str(confusion_path))

        mlflow.log_dict(
            {"classes": encoder.classes_.tolist()},
            "label_mapping.json",
        )

        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(
                X_train[:5],
                model.predict(X_train[:5]),
            ),
            input_example=X_train[:2],
        )

        mlflow.log_param("model_uri", info.model_uri)

        results.append(
            {
                "run_name": run_name,
                "run_id": run.info.run_id,
                "C": c,
                **metrics,
            }
        )

        print("\n", run_name)
        print("Accuracy :", round(metrics["accuracy"], 4))
        print("Precision :", round(metrics["precision_macro"], 4))
        print("Recall :", round(metrics["recall_macro"], 4))
        print("F1 macro :", round(metrics["f1_macro"], 4))
        print("Training time :", round(training_time, 2), "s")


summary = pd.DataFrame(results).sort_values(
    ["f1_macro", "C"],
    ascending=[False, True],
)

summary.to_csv(
    OUTPUT / "classification_comparison.csv",
    index=False,
)

(OUTPUT / "latest_batch.txt").write_text(
    batch_id,
    encoding="utf-8",
)

print("\n===== COMPARAISON DES MODELES =====")
print(summary.to_string(index=False))

print("\nMeilleure configuration :")
print(summary.iloc[0]["run_name"])

print("\nBatch ID :", batch_id)
