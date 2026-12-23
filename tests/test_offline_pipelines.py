import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from backend.app.classifier import (
    check_dataset,
    evaluate_classifier,
    fix_intent_classes,
    fix_train_test_split,
    train_classifier,
)
from backend.app.rag import ingest_documents


def redirect_paths(monkeypatch, module, directory):
    for name, value in vars(module).copy().items():
        if name.endswith("_PATH") and isinstance(value, Path):
            monkeypatch.setattr(module, name, directory / value.name)

    for name in ("RESULTS_DIR", "FIGURES_DIR", "MODELS_DIR"):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, directory)


def make_dataset(prefix, count):
    rows = []

    for intent, domain in [
        ("permis", "permis"),
        ("carte_grise", "vehicule"),
    ]:
        for index in range(count):
            rows.append(
                {
                    "id": len(rows) + 1,
                    "text": f"{intent} {prefix} {index}",
                    "domain": domain,
                    "intent": intent,
                }
            )

    return pd.DataFrame(rows)


def test_complete_dataset_analysis(tmp_path, monkeypatch):
    redirect_paths(monkeypatch, check_dataset, tmp_path)

    check_dataset.plt.switch_backend("Agg")

    train = make_dataset("train", 10)
    test = make_dataset("test", 2)

    train.to_csv(check_dataset.TRAIN_PATH, index=False)
    test.to_csv(check_dataset.TEST_PATH, index=False)

    check_dataset.main()

    summary = pd.read_csv(tmp_path / "dataset_summary.csv")

    assert summary["rows"].tolist() == [20, 4]
    assert summary["missing_values"].sum() == 0

    comparison = pd.read_csv(tmp_path / "train_test_comparison.csv")

    overlap = comparison.loc[
        comparison["indicator"] == "overlapping_texts",
        "value",
    ].iloc[0]

    assert int(overlap) == 0
    assert (tmp_path / "train_domain_distribution.png").exists()


def test_training_and_evaluation_pipeline(tmp_path, monkeypatch):
    redirect_paths(monkeypatch, train_classifier, tmp_path)
    redirect_paths(monkeypatch, evaluate_classifier, tmp_path)

    evaluate_classifier.plt.switch_backend("Agg")

    monkeypatch.setattr(train_classifier, "EXPECTED_INTENT_COUNT", 2)
    monkeypatch.setattr(train_classifier, "EXPECTED_DOMAIN_COUNT", 2)

    train = make_dataset("train", 10)
    test = make_dataset("test", 2)

    test.loc[test.index[-1], "text"] = "permis ambigu test"

    train.to_csv(train_classifier.TRAIN_PATH, index=False)
    test.to_csv(train_classifier.TEST_PATH, index=False)

    encoder = Mock()
    encoder.get_sentence_embedding_dimension.return_value = 2

    encoder.encode.side_effect = lambda texts, **kwargs: np.array(
        [[1.0, 0.0] if text.startswith("permis") else [0.0, 1.0] for text in texts]
    )

    monkeypatch.setattr(
        train_classifier,
        "SentenceTransformer",
        Mock(return_value=encoder),
    )

    train_classifier.main()

    assert train_classifier.CLASSIFIER_PATH.exists()
    assert train_classifier.LABEL_ENCODER_PATH.exists()
    assert train_classifier.TEST_EMBEDDINGS_PATH.exists()

    evaluate_classifier.main()

    summary = json.loads(evaluate_classifier.SUMMARY_PATH.read_text(encoding="utf-8"))

    assert summary["test_examples"] == 4
    assert summary["correct_predictions"] == 3
    assert summary["incorrect_predictions"] == 1
    assert summary["accuracy"] == pytest.approx(0.75)

    assert evaluate_classifier.CLASSIFICATION_REPORT_PATH.exists()
    assert evaluate_classifier.CONFUSION_MATRIX_PATH.exists()


def test_stratified_dataset_split(tmp_path, monkeypatch):
    redirect_paths(monkeypatch, fix_train_test_split, tmp_path)

    dataset = make_dataset("split", 10)

    dataset.iloc[:16].to_csv(fix_train_test_split.TRAIN_PATH, index=False)
    dataset.iloc[16:].to_csv(fix_train_test_split.TEST_PATH, index=False)

    fix_train_test_split.main()

    train = pd.read_csv(fix_train_test_split.TRAIN_PATH)
    test = pd.read_csv(fix_train_test_split.TEST_PATH)

    assert len(train) == 16
    assert len(test) == 4
    assert train["intent"].value_counts().tolist() == [8, 8]
    assert test["intent"].value_counts().tolist() == [2, 2]
    assert not set(train["text"]) & set(test["text"])
    assert fix_train_test_split.BACKUP_TRAIN_PATH.exists()
    assert fix_train_test_split.BACKUP_TEST_PATH.exists()


def test_intent_dataset_correction(tmp_path, monkeypatch):
    redirect_paths(monkeypatch, fix_intent_classes, tmp_path)

    rows = []

    def add_examples(intent, count):
        for index in range(count):
            rows.append(
                {
                    "id": len(rows) + 1,
                    "text": f"Exemple {intent} {index}",
                    "domain": "contact_reclamation",
                    "intent": intent,
                }
            )

    for number in range(59):
        add_examples(f"intent_{number}", 250)

    add_examples("prise_rendez_vous", 200)
    add_examples("horaires_agence", 50)

    dataset = pd.DataFrame(rows)

    dataset.iloc[:12000].to_csv(fix_intent_classes.ORIGINAL_TRAIN_PATH, index=False)
    dataset.iloc[12000:].to_csv(fix_intent_classes.ORIGINAL_TEST_PATH, index=False)

    fix_intent_classes.main()

    train = pd.read_csv(fix_intent_classes.FINAL_TRAIN_PATH)
    test = pd.read_csv(fix_intent_classes.FINAL_TEST_PATH)

    combined = pd.concat([train, test], ignore_index=True)

    assert len(train) == 12000
    assert len(test) == 3000
    assert combined["intent"].nunique() == 60
    assert "horaires_agence" not in combined["intent"].values
    assert combined["intent"].value_counts().min() == 250
    assert combined["intent"].value_counts().max() == 250
    assert combined["text"].is_unique


def test_document_ingestion_pipeline(tmp_path, monkeypatch):
    documents = tmp_path / "documents"
    folder = documents / "permis"
    folder.mkdir(parents=True)

    (folder / "perte.md").write_text(
        "# Perte du permis\n\n" "- Intentions concernées :\n" "  - permis_perte\n",
        encoding="utf-8",
    )

    (folder / "information.md").write_text(
        "# Informations générales\n\n" "Document de test.",
        encoding="utf-8",
    )

    chroma = tmp_path / "chroma_test"
    chroma.mkdir()
    (chroma / "old.txt").write_text("ancien index")

    monkeypatch.setattr(ingest_documents, "DOCUMENTS_DIR", documents)
    monkeypatch.setattr(ingest_documents, "CHROMA_DIR", chroma)

    model = Mock()
    model.encode.side_effect = lambda texts, **kwargs: np.array(
        [[1.0, 0.0] for _ in texts]
    )

    collection = Mock()
    collection.count.return_value = 2

    client = Mock()
    client.get_or_create_collection.return_value = collection

    monkeypatch.setattr(
        ingest_documents,
        "SentenceTransformer",
        Mock(return_value=model),
    )

    monkeypatch.setattr(
        ingest_documents.chromadb,
        "PersistentClient",
        Mock(return_value=client),
    )

    ingest_documents.ingest_documents()

    collection.add.assert_called_once()
    payload = collection.add.call_args.kwargs

    assert len(payload["ids"]) == 2
    assert len(set(payload["ids"])) == 2
    assert len(payload["embeddings"]) == 2

    assert all(metadata["domain"] == "permis" for metadata in payload["metadatas"])

    assert not (chroma / "old.txt").exists()
