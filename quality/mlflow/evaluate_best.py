import json
import time
from pathlib import Path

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
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "backend" / "data"
MODELS = ROOT / "backend" / "models"
OUTPUT = ROOT / "qa-out" / "mlflow"

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Selection du meilleur modele sur la validation
comparison = pd.read_csv(OUTPUT / "classification_comparison.csv")

best = comparison.sort_values(["f1_macro", "C"], ascending=[False, True]).iloc[0]

best_c = float(best["C"])
validation_run_id = str(best["run_id"])

validation_run = mlflow.get_run(validation_run_id)

if validation_run.info.status != "FINISHED":
    raise RuntimeError("Validation non terminee.")

if not np.isclose(validation_run.data.metrics["f1_macro"], float(best["f1_macro"])):
    raise RuntimeError("Score de validation incoherent.")

print("Meilleur modele :", best["run_name"])
print("C :", best_c)
print("F1 validation :", best["f1_macro"])

# Chargement des donnees
train_df = pd.read_csv(DATA / "train.csv")
test_df = pd.read_csv(DATA / "test.csv")

X_train = np.load(MODELS / "train_embeddings.npy")
X_test = np.load(MODELS / "test_embeddings.npy")

if len(X_train) != len(train_df):
    raise ValueError("Donnees train incoherentes.")

if len(X_test) != len(test_df):
    raise ValueError("Donnees test incoherentes.")

if X_train.shape[1] != 384 or X_test.shape[1] != 384:
    raise ValueError("Dimension embeddings incorrecte.")

if not np.isfinite(X_train).all():
    raise ValueError("Embeddings train invalides.")

if not np.isfinite(X_test).all():
    raise ValueError("Embeddings test invalides.")

encoder = LabelEncoder()

y_train = encoder.fit_transform(train_df["intent"])
y_test = encoder.transform(test_df["intent"])

print("Train :", X_train.shape)
print("Test :", X_test.shape)
print("Intentions :", len(encoder.classes_))

# Experience distincte pour l'evaluation finale
mlflow.set_experiment("NARSA-Intent-Classification-Final")

with mlflow.start_run(run_name=f"Final-LR-C{best_c:g}") as run:

    params = {
        "C": best_c,
        "solver": "lbfgs",
        "max_iter": 2000,
        "random_state": 42,
    }

    mlflow.log_params(params)

    mlflow.log_params(
        {
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "embedding_dimension": X_train.shape[1],
            "number_of_classes": len(encoder.classes_),
            "validation_run_id": validation_run_id,
            "f1_threshold": 0.90,
        }
    )

    mlflow.set_tag("phase", "final_test")

    model = LogisticRegression(**params)

    with threadpool_limits(limits=4):
        start = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - start

        start = time.perf_counter()
        predictions = model.predict(X_test)
        prediction_time = (time.perf_counter() - start) * 1000 / len(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
        "training_time_s": training_time,
        "prediction_time_ms": prediction_time,
    }

    mlflow.log_metrics(metrics)

    # Rapport de classification
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0,
    )

    mlflow.log_dict(report, "classification_report.json")

    mlflow.log_dict(
        {"classes": encoder.classes_.tolist()},
        "label_mapping.json",
    )

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(15, 15))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        cmap="Blues",
        include_values=False,
        ax=ax,
    )

    ax.set_title("NARSA - Final Test Confusion Matrix")
    ax.tick_params(labelsize=6)

    plt.tight_layout()

    matrix_path = OUTPUT / "confusion_final.png"
    fig.savefig(matrix_path, dpi=150)
    plt.close(fig)

    mlflow.log_artifact(str(matrix_path))

    # Enregistrement du modele
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=infer_signature(
            X_train[:10],
            model.predict(X_train[:10]),
        ),
        input_example=X_train[:2],
    )

    mlflow.log_param("model_uri", info.model_uri)

    passed = metrics["f1_macro"] >= 0.90

    mlflow.set_tag("quality_gate", "PASSED" if passed else "FAILED")

    results = {
        "run_id": run.info.run_id,
        "model_uri": info.model_uri,
        "selected_C": best_c,
        "validation_run_id": validation_run_id,
        "validation_f1": float(best["f1_macro"]),
        **metrics,
        "quality_gate": "PASSED" if passed else "FAILED",
    }

    result_path = OUTPUT / "final_evaluation.json"

    result_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    mlflow.log_artifact(str(result_path))

    print("\n===== EVALUATION FINALE =====")

    for key, value in metrics.items():
        print(f"{key}: {value:.6f}")

    print("Quality Gate :", results["quality_gate"])
    print("Run ID :", run.info.run_id)
    print("Model URI :", info.model_uri)

if not passed:
    raise SystemExit(1)
