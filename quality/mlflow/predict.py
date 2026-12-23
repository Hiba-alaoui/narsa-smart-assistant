import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "qa-out" / "mlflow"

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

MODEL_NAME = "NARSAIntentClassifier"
ALIAS = "champion"

# Recuperation du modele enregistre
version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)

model_uri = f"models:/{MODEL_NAME}@{ALIAS}"

model = mlflow.sklearn.load_model(model_uri)

# Recuperation des intentions depuis MLflow
run_id = version.tags["evaluation_run_id"]

mapping = mlflow.artifacts.load_dict(f"runs:/{run_id}/label_mapping.json")

classes = np.asarray(mapping["classes"])

# Chargement des donnees de test
test_df = pd.read_csv(ROOT / "backend" / "data" / "test.csv")

X_test = np.load(ROOT / "backend" / "models" / "test_embeddings.npy")

if len(X_test) != len(test_df):
    raise ValueError("Donnees test incoherentes.")

# Prediction avec le modele champion
predictions = model.predict(X_test)
predicted_intents = classes[predictions.astype(int)]

actual_intents = test_df["intent"].to_numpy()

accuracy = accuracy_score(actual_intents, predicted_intents)

f1 = f1_score(
    actual_intents,
    predicted_intents,
    average="macro",
    zero_division=0,
)

# Verification de la reproductibilite
original_run = client.get_run(run_id)

passed = np.isclose(accuracy, original_run.data.metrics["accuracy"]) and np.isclose(
    f1, original_run.data.metrics["f1_macro"]
)

print("\n===== MLFLOW INFERENCE =====")
print("Modele :", MODEL_NAME)
print("Version :", version.version)
print("Alias :", ALIAS)
print("URI :", model_uri)

# Selection reproductible de six exemples
examples = test_df.sample(n=6, random_state=42)

text_column = next(
    (
        col
        for col in ["question", "text", "utterance", "sentence", "query"]
        if col in test_df.columns
    ),
    None,
)

for number, idx in enumerate(examples.index, 1):

    print(f"\n--- Exemple {number} ---")

    if text_column:
        print("Question :", test_df.loc[idx, text_column])

    print("Intention attendue :", actual_intents[idx])
    print("Intention predite  :", predicted_intents[idx])

    status = "CORRECT" if actual_intents[idx] == predicted_intents[idx] else "INCORRECT"

    print("Resultat :", status)

correct = int(np.sum(actual_intents == predicted_intents))

print("\n===== RESULTATS GLOBAUX =====")
print("Nombre de predictions :", len(X_test))
print("Predictions correctes :", correct)
print("Predictions incorrectes :", len(X_test) - correct)
print(f"Accuracy : {accuracy:.6f}")
print(f"F1-score : {f1:.6f}")

status = "PASSED" if passed else "FAILED"

print("Inference Test :", status)

summary = {
    "model": MODEL_NAME,
    "version": str(version.version),
    "alias": ALIAS,
    "samples": len(X_test),
    "correct": correct,
    "incorrect": len(X_test) - correct,
    "accuracy": accuracy,
    "f1_macro": f1,
    "inference_test": status,
}

(OUTPUT / "inference_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

if not passed:
    raise SystemExit(1)
