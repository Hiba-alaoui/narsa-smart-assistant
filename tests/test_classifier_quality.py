from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from backend.app.classifier import check_dataset, evaluate_classifier


@pytest.fixture
def sample_dataset():
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "text": ["  Mon   permis  ", "Carte grise", "Carte grise"],
            "domain": ["permis", "vehicule", "vehicule"],
            "intent": ["permis", "carte_grise", "carte_grise"],
        }
    )


def test_valid_dataset_columns(sample_dataset):
    check_dataset.validate_columns(sample_dataset, "test")


def test_missing_dataset_columns(sample_dataset):
    invalid = sample_dataset.drop(columns=["intent"])

    with pytest.raises(ValueError, match="Colonnes manquantes"):
        check_dataset.validate_columns(invalid, "test")


def test_clean_dataset_text(sample_dataset):
    cleaned = check_dataset.clean_text_columns(sample_dataset)

    assert cleaned.loc[0, "text"] == "Mon permis"
    assert sample_dataset.loc[0, "text"] == "  Mon   permis  "


def test_load_dataset(tmp_path, sample_dataset):
    path = tmp_path / "dataset.csv"
    sample_dataset.to_csv(path, index=False)

    result = check_dataset.load_dataset(path, "test")

    pd.testing.assert_frame_equal(result, sample_dataset)


def test_missing_dataset_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        check_dataset.load_dataset(tmp_path / "missing.csv", "test")


def test_detect_duplicates(tmp_path, monkeypatch, sample_dataset):
    monkeypatch.setattr(check_dataset, "RESULTS_DIR", tmp_path)

    result = check_dataset.analyze_duplicates(sample_dataset, "test")

    assert result["text_duplicates"] == 1
    assert result["id_duplicates"] == 0
    assert result["full_duplicates"] == 0
    assert result["text_intent_duplicates"] == 1


def test_perfect_classification_metrics():
    labels = np.array([0, 1, 0, 1])

    result = evaluate_classifier.calculate_global_metrics(labels, labels)

    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["weighted_f1"] == 1.0


def test_imperfect_classification_metrics():
    actual = np.array([0, 1, 0, 1])
    predicted = np.array([0, 1, 1, 0])

    result = evaluate_classifier.calculate_global_metrics(actual, predicted)

    assert result["accuracy"] == pytest.approx(0.5)
    assert result["macro_f1"] == pytest.approx(0.5)


def test_build_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(
        evaluate_classifier,
        "PREDICTIONS_PATH",
        tmp_path / "predictions.csv",
    )
    monkeypatch.setattr(
        evaluate_classifier,
        "ERRORS_PATH",
        tmp_path / "errors.csv",
    )

    dataset = pd.DataFrame(
        {
            "id": [1, 2],
            "text": ["Mon permis", "Ma carte grise"],
            "intent": ["permis", "carte_grise"],
            "domain": ["permis", "vehicule"],
        }
    )

    encoder = LabelEncoder()
    encoder.fit(["carte_grise", "permis"])

    classifier = Mock()
    classifier.predict.return_value = np.array([1, 1])
    classifier.predict_proba.return_value = np.array([[0.1, 0.9], [0.45, 0.55]])

    result = evaluate_classifier.build_predictions_dataframe(
        dataset,
        classifier,
        encoder,
        {"permis": "permis", "carte_grise": "vehicule"},
        np.array([[1.0, 0.0], [0.0, 1.0]]),
    )

    assert result["correct"].tolist() == [True, False]
    assert result["confidence"].tolist() == [0.9, 0.55]
    assert result["below_threshold"].tolist() == [False, True]
    assert (tmp_path / "predictions.csv").exists()
    assert len(pd.read_csv(tmp_path / "errors.csv")) == 1
