from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


def start_app(monkeypatch):
    monkeypatch.syspath_prepend(str(APP_PATH.parent))
    app = AppTest.from_file(
        str(APP_PATH),
        default_timeout=20,
    ).run()

    assert len(app.exception) == 0
    return app


def test_streamlit_initial_state(monkeypatch):
    app = start_app(monkeypatch)

    messages = app.session_state["messages"]

    assert len(messages) == 1
    assert messages[0]["role"] == "assistant"
    assert len(app.chat_input) == 1
    assert app.slider[0].value == 3


def test_streamlit_successful_conversation(monkeypatch):
    response_data = {
        "answer": "Voici une réponse documentaire de test.",
        "question": "Comment renouveler mon permis ?",
        "domain": "permis",
        "intent": "permis_renouvellement",
        "confidence": 0.98,
        "generated": True,
        "finish_reason": "stop",
        "forms": [
            {
                "title": "Formulaire de test",
                "filename": "test.pdf",
                "download_url": "/forms/test.pdf",
            }
        ],
        "service_links": [
            {
                "label": "Service officiel",
                "url": "https://www.narsa.ma",
            }
        ],
        "sources": [
            {
                "title": "Document de test",
                "filename": "test.md",
                "best_similarity_score": 0.95,
            }
        ],
        "metadata": {
            "generation_attempts": 1,
            "used_contexts_count": 1,
            "classification_time_ms": 10.0,
            "retrieval_time_ms": 15.0,
            "generation_time_ms": 20.0,
            "total_time_ms": 45.0,
        },
    }

    response = Mock()
    response.json.return_value = response_data
    post = Mock(return_value=response)

    monkeypatch.setattr(requests, "post", post)

    app = start_app(monkeypatch)

    app.checkbox[0].set_value(True).run()

    app.chat_input[0].set_value("Comment renouveler mon permis ?").run()

    assert len(app.exception) == 0
    assert len(app.error) == 0

    messages = app.session_state["messages"]

    assert len(messages) == 3
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == response_data["answer"]
    assert messages[-1]["metadata"] == response_data

    post.assert_called_once()

    assert post.call_args.kwargs["json"]["top_k"] == 3
    assert len(app.metric) >= 2

    app.chat_input[0].set_value("Quels documents faut-il ?").run()

    assert len(app.exception) == 0

    context = post.call_args.kwargs["json"]["context"]

    assert context["previous_domain"] == "permis"
    assert context["previous_intent"] == "permis_renouvellement"

    app.button[0].click().run()

    assert len(app.exception) == 0
    assert len(app.session_state["messages"]) == 1


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            requests.ConnectionError("Connexion"),
            "Impossible de se connecter",
        ),
        (
            requests.Timeout("Timeout"),
            "trop de temps",
        ),
        (
            requests.HTTPError("HTTP 500"),
            "erreur",
        ),
        (
            RuntimeError("Erreur inattendue"),
            "inattendue",
        ),
    ],
)
def test_streamlit_api_errors(
    monkeypatch,
    error,
    expected,
):
    monkeypatch.setattr(
        requests,
        "post",
        Mock(side_effect=error),
    )

    app = start_app(monkeypatch)

    app.chat_input[0].set_value("Comment renouveler mon permis ?").run()

    assert len(app.exception) == 0
    assert len(app.error) >= 1
    assert expected in app.error[0].value

    messages = app.session_state["messages"]

    assert messages[-1]["role"] == "assistant"
    assert expected in messages[-1]["content"]
    assert messages[-1]["metadata"] is None
