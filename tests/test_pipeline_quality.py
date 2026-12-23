import numpy as np
import pandas as pd
import pytest

from backend.app.classifier import fix_intent_classes, train_classifier
from backend.app.rag import ingest_documents


def test_training_dataset_loading(tmp_path):
    path = tmp_path / "train.csv"

    pd.DataFrame(
        {
            "id": [1, 2],
            "text": ["  Mon   permis  ", "Carte grise"],
            "domain": ["permis", "vehicule"],
            "intent": ["permis", "carte_grise"],
        }
    ).to_csv(path, index=False)

    result = train_classifier.load_dataset(path, "Train")

    assert len(result) == 2
    assert result.loc[0, "text"] == "Mon permis"


def test_training_dataset_invalid_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"text": ["Permis"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Colonnes manquantes"):
        train_classifier.load_dataset(path, "Train")


def test_intent_domain_mapping(monkeypatch):
    monkeypatch.setattr(train_classifier, "EXPECTED_INTENT_COUNT", 2)

    dataset = pd.DataFrame(
        {
            "intent": ["perte", "perte", "achat"],
            "domain": ["permis", "permis", "vehicule"],
        }
    )

    result = train_classifier.build_intent_to_domain_mapping(dataset)

    assert result == {
        "perte": "permis",
        "achat": "vehicule",
    }


def test_inconsistent_intent_domain():
    dataset = pd.DataFrame(
        {
            "intent": ["perte", "perte"],
            "domain": ["permis", "vehicule"],
        }
    )

    with pytest.raises(ValueError, match="plusieurs domaines"):
        train_classifier.build_intent_to_domain_mapping(dataset)


def test_train_small_classifier():
    embeddings = np.array([[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]])
    labels = np.array([0, 0, 0, 1, 1, 1])

    model = train_classifier.train_classifier(embeddings, labels)

    metrics = train_classifier.evaluate_quickly(
        model, embeddings, embeddings, labels, labels
    )

    assert metrics["train_accuracy"] == 1.0
    assert metrics["test_accuracy"] == 1.0


def test_create_appointment_examples():
    result = fix_intent_classes.create_appointment_examples(100)

    assert len(result) == 50
    assert result["id"].is_unique
    assert result["text"].is_unique
    assert result["id"].iloc[0] == 100
    assert set(result["intent"]) == {"prise_rendez_vous"}
    assert set(result["domain"]) == {"contact_reclamation"}


def test_document_normalization():
    content = "\ufeff  Bonjour   NARSA\r\n\r\n\r\nPermis  "

    assert ingest_documents.normalize_text(content) == ("Bonjour NARSA\n\nPermis")


def test_document_splitting():
    content = "A" * 250

    chunks = ingest_documents.split_text(content, chunk_size=100, overlap=20)

    assert len(chunks) == 3
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert chunks[0][-20:] == chunks[1][:20]


def test_empty_document():
    assert ingest_documents.split_text("   ") == []


def test_extract_document_metadata():
    content = (
        "# Perte du permis\n\n"
        "- Intentions concernées :\n"
        "  - permis_perte\n"
        "  - permis_vol\n"
        "  - permis_perte\n"
        "## Documents nécessaires\n"
    )

    assert ingest_documents.extract_title(content, "Sans titre") == "Perte du permis"

    assert ingest_documents.extract_intents(content) == [
        "permis_perte",
        "permis_vol",
    ]


def test_chunk_id_stability():
    first = ingest_documents.create_chunk_id("permis/document.md", 0, "Contenu")

    second = ingest_documents.create_chunk_id("permis/document.md", 0, "Contenu")

    different = ingest_documents.create_chunk_id("permis/document.md", 1, "Contenu")

    assert first == second
    assert first != different
    assert len(first) == 64


def test_load_markdown_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_documents, "DOCUMENTS_DIR", tmp_path)

    folder = tmp_path / "permis"
    folder.mkdir()

    (folder / "perte.md").write_text(
        "# Perte du permis\n\n" "- Intentions concernées :\n" "  - permis_perte\n",
        encoding="utf-8",
    )

    (folder / "empty.md").write_text("", encoding="utf-8")

    documents = ingest_documents.load_markdown_documents()

    assert len(documents) == 1
    assert documents[0]["domain"] == "permis"
    assert documents[0]["title"] == "Perte du permis"
    assert documents[0]["intents"] == ["permis_perte"]
    assert documents[0]["relative_path"] == "permis/perte.md"
