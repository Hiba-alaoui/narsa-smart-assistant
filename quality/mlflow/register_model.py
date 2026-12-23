import json
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "qa-out" / "mlflow"

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()

MODEL_NAME = "NARSAIntentClassifier"
ALIAS = "champion"
F1_THRESHOLD = 0.90

# Chargement des resultats de l'evaluation finale
results = json.loads((OUTPUT / "final_evaluation.json").read_text(encoding="utf-8"))

run = client.get_run(results["run_id"])

f1 = run.data.metrics["f1_macro"]
accuracy = run.data.metrics["accuracy"]

# Validation avant enregistrement
if run.info.status != "FINISHED":
    raise RuntimeError("Evaluation non terminee.")

if run.data.tags.get("quality_gate") != "PASSED":
    raise RuntimeError("Quality Gate non valide.")

if f1 < F1_THRESHOLD:
    raise RuntimeError("F1-score insuffisant.")

model_uri = run.data.params["model_uri"]

# Enregistrement dans le Model Registry
version = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME,
)

# Informations de tracabilite
client.set_model_version_tag(MODEL_NAME, version.version, "accuracy", str(accuracy))

client.set_model_version_tag(MODEL_NAME, version.version, "f1_macro", str(f1))

client.set_model_version_tag(MODEL_NAME, version.version, "quality_gate", "PASSED")

client.set_model_version_tag(
    MODEL_NAME, version.version, "evaluation_run_id", results["run_id"]
)

client.update_model_version(
    name=MODEL_NAME,
    version=version.version,
    description=(
        "NARSA intent classifier. "
        "Logistic Regression C=10, "
        "60 intents, 384-dimensional embeddings. "
        "Validated on 3000 test samples."
    ),
)

# Verification du chargement avant attribution
mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version.version}")

# Attribution de l'alias champion
client.set_registered_model_alias(
    MODEL_NAME,
    ALIAS,
    version.version,
)

print("\n===== MODEL REGISTRY =====")
print("Modele :", MODEL_NAME)
print("Version :", version.version)
print("Alias :", ALIAS)
print("Accuracy :", accuracy)
print("F1-score :", f1)
print("Quality Gate : PASSED")
print("URI :", f"models:/{MODEL_NAME}@{ALIAS}")
print("Enregistrement termine avec succes.")
