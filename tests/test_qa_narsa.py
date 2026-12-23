from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.classifier.classifier_service import IntentClassifierService
from backend.app.decision.decision_router import select_route
from backend.app.main import app

client = TestClient(app)


@pytest.mark.parametrize(
    "intent,score,flag,expected",
    [
        ("permis_perte", 0.5999, False, "clarification"),
        ("permis_perte", 0.60, False, "rag"),
        ("permis_perte", 0.95, True, "clarification"),
        ("paiement_amende", 0.75, False, "mcp"),
        ("appel_urgence", 0.80, False, "direct_response"),
    ],
)
def test_boundary(intent, score, flag, expected):
    route, reason = select_route(
        dict(intent=intent, confidence=score, needs_clarification=flag)
    )
    assert route == expected
    assert reason.strip()


def test_normalization():
    clean = IntentClassifierService.normalize_text
    assert clean("  mon   permis\n") == "mon permis"
    with pytest.raises(ValueError):
        clean("   ")
    with pytest.raises(TypeError):
        clean(None)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "x"},
        {"question": "permis", "top_k": 0},
        {"question": "permis", "top_k": 11},
        {"question": "permis", "session_id": "a" * 65},
        {"question": "permis", "context": {}},
    ],
)
def test_invalid_ask(body):
    assert client.post("/ask", json=body).status_code == 422


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"


@pytest.mark.parametrize("k", [1, 10])
def test_classify_contract(k):
    with patch("backend.app.routes.classification.predict_intent") as fake:
        fake.return_value = dict(
            text="permis",
            normalized_text="permis",
            domain="permis",
            intent="permis_perte",
            confidence=0.8,
            confidence_threshold=0.6,
            needs_clarification=False,
            alternatives=[],
        )
        res = client.post("/classify", json={"text": "permis", "top_k": k})
        assert res.status_code == 200
        assert res.json()["intent"] == "permis_perte"
        fake.assert_called_once_with(text="permis", top_k=k)


def test_route_http_success():
    with patch("backend.app.decision.decision_router.predict_intent") as fake:
        fake.return_value = dict(
            text="permis",
            normalized_text="permis",
            domain="permis",
            intent="permis_perte",
            confidence=0.8,
            confidence_threshold=0.6,
            needs_clarification=False,
            alternatives=[],
        )

        response = client.post(
            "/route",
            json={"text": "permis", "top_k": 3},
        )

        assert response.status_code == 200
        assert response.json()["route"] == "rag"
        assert response.json()["reason"]
        assert response.json()["classification"]["intent"] == "permis_perte"

        fake.assert_called_once_with(text="permis", top_k=3)


@pytest.mark.parametrize(
    "path,target",
    [
        (
            "/route",
            "backend.app.decision.decision_router.predict_intent",
        ),
        (
            "/classify",
            "backend.app.routes.classification.predict_intent",
        ),
    ],
)
@pytest.mark.parametrize(
    "error,status",
    [
        (ValueError("Texte invalide"), 400),
        (RuntimeError("Modele indisponible"), 500),
    ],
)
def test_api_error_handling(path, target, error, status):
    with patch(target, side_effect=error):
        response = client.post(
            path,
            json={"text": "permis", "top_k": 3},
        )

        assert response.status_code == status
        assert "detail" in response.json()
