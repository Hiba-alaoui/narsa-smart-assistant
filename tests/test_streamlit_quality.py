from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from streamlit.testing.v1 import AppTest


@pytest.fixture
def interface(monkeypatch):
    frontend_dir = Path(__file__).resolve().parents[1] / "frontend"

    monkeypatch.syspath_prepend(str(frontend_dir))

    app = AppTest.from_file(
        str(frontend_dir / "app.py"),
        default_timeout=30,
    ).run()

    assert not app.exception

    return app


def test_streamlit_initial_display(interface):
    assert len(interface.session_state["messages"]) == 1

    message = interface.session_state["messages"][0]

    assert message["role"] == "assistant"
    assert "NARSA" in message["content"]
    assert len(interface.chat_input) == 1


def test_streamlit_question_and_response(interface, monkeypatch):
    response = Mock()

    response.json.return_value = {
        "answer": "Voici les documents nécessaires.",
        "question": "Comment renouveler mon permis ?",
        "domain": "permis",
        "intent": "renouvellement",
        "confidence": 0.95,
        "generated": True,
        "finish_reason": "stop",
        "sources": [
            {
                "title": "Guide permis",
                "filename": "permis.md",
                "best_similarity_score": 0.90,
            }
        ],
        "forms": [
            {
                "title": "Formulaire de renouvellement",
                "filename": "permis.pdf",
                "download_url": "/forms/permis.pdf",
            }
        ],
        "metadata": {
            "generation_attempts": 1,
            "used_contexts_count": 2,
        },
    }

    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)

    interface.sidebar.checkbox[0].set_value(True).run()

    interface.chat_input[0].set_value("Comment renouveler mon permis ?").run()

    assert not interface.exception

    messages = interface.session_state["messages"]

    assert messages[-2]["role"] == "user"
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["content"] == ("Voici les documents nécessaires.")

    post.assert_called_once()


def test_streamlit_reset_conversation(interface):
    interface.session_state["messages"] = [
        {"role": "user", "content": "Bonjour", "metadata": None}
    ]

    interface.run()
    interface.sidebar.button[0].click().run()

    assert not interface.exception
    assert len(interface.session_state["messages"]) == 1
    assert interface.session_state["messages"][0]["role"] == ("assistant")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            requests.ConnectionError(),
            "Impossible de se connecter",
        ),
        (
            requests.Timeout(),
            "trop de temps",
        ),
        (
            requests.HTTPError("500"),
            "L’API a retourné une erreur",
        ),
        (
            RuntimeError("Erreur de test"),
            "Une erreur inattendue",
        ),
    ],
)
def test_streamlit_api_errors(interface, monkeypatch, error, expected):
    monkeypatch.setattr(
        requests,
        "post",
        Mock(side_effect=error),
    )

    interface.chat_input[0].set_value("Comment renouveler mon permis ?").run()

    assert not interface.exception
    assert len(interface.error) > 0
    assert expected in interface.error[0].value
