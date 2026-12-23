import hashlib
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = ROOT / "quality" / "ragas" / "ragas_full_summary.csv"

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment("NARSA-RAG-Evaluation")

# Chargement des resultats RAGAS existants
df = pd.read_csv(
    CSV_PATH,
    sep=";",
    encoding="utf-8-sig",
)

groups = {
    "all": "RAGAS-Global",
    "fr": "RAGAS-French",
    "ar": "RAGAS-Arabic",
    "darija": "RAGAS-Darija",
    "arabizi": "RAGAS-Arabizi",
}

expected_metrics = {
    "faithfulness",
    "response_relevancy",
    "context_precision",
    "context_recall",
}

if set(df["group"]) != set(groups):
    raise ValueError("Groupes RAGAS incorrects.")

if not df["mean"].between(0, 1).all():
    raise ValueError("Scores RAGAS invalides.")

for group in groups:
    rows = df[df["group"] == group]

    if set(rows["metric"]) != expected_metrics or len(rows) != 4:
        raise ValueError(f"Metriques invalides : {group}")

# Empreinte du fichier source
source_hash = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()

print("===== IMPORTATION RAGAS DANS MLFLOW =====")

for group, run_name in groups.items():

    rows = df[df["group"] == group]

    first = rows.iloc[0]

    with mlflow.start_run(run_name=run_name):

        mlflow.log_params(
            {
                "evaluation_tool": "RAGAS",
                "language_group": group,
                "documentary_cases": int(first["documentary_cases"]),
                "eligible_cases": int(first["eligible_cases"]),
                "fully_scored_cases": int(first["fully_scored_cases"]),
            }
        )

        mlflow.log_metrics({"eligibility_rate": float(first["eligibility_rate"])})

        for _, row in rows.iterrows():

            metric_name = str(row["metric"])

            mlflow.log_metric(metric_name, float(row["mean"]))

            mlflow.log_param(f"{metric_name}_scored_cases", int(row["scored_cases"]))

        mlflow.set_tags(
            {
                "component": "RAG",
                "project": "NARSA Smart Assistant",
                "evaluation_type": "imported_results",
                "source_sha256": source_hash,
            }
        )

        mlflow.log_artifact(str(CSV_PATH))

        print(f"\n--- {run_name} ---")
        print("Cas documentaires :", first["documentary_cases"])
        print("Cas evalues :", first["eligible_cases"])

        for _, row in rows.iterrows():
            print(f"{row['metric']}: {row['mean']:.6f}")

print("\nImportation des 5 runs terminee avec succes.")
