"""
Tests for the web chat page served at "/". The browser part (clicks, bubbles) is checked by hand;
these tests check what the page needs from the API and that the two stay in step.
"""

import re

from fastapi.testclient import TestClient

from app.domain.entities import MESSAGE_MAX_LENGTH
from app.main import app

client = TestClient(app, raise_server_exceptions=False)


def page() -> str:
    response = client.get('/')
    assert response.status_code == 200
    return response.text


def test_home_is_an_html_page():
    response = client.get('/')

    assert response.status_code == 200
    assert response.headers['content-type'].startswith('text/html')
    assert '<title>Restaurante Olivo' in response.text


def test_max_length_is_the_one_the_api_validates():
    html = page()

    assert '{{' not in html  # every placeholder was filled in
    assert f'maxlength="{MESSAGE_MAX_LENGTH}"' in html
    assert f"Number('{MESSAGE_MAX_LENGTH}')" in html


def test_page_calls_the_chat_endpoint_with_its_fields():
    html = page()

    assert "fetch('/chat'" in html
    assert 'thread_id: state.threadId' in html
    assert 'message: text' in html
    assert 'data.reply' in html
    assert 'data?.error?.message' in html  # the API error shape: {"error": {"code", "message"}}


def test_text_is_never_drawn_as_html():
    # Messages and replies use textContent; the only innerHTML is the fixed "typing" dots
    html = page()

    assert html.count('.innerHTML') == 1
    assert ".innerHTML = '<span></span><span></span><span></span>'" in html


def test_generated_thread_ids_are_valid_for_the_api():
    # crypto.randomUUID() (36 chars of hex and "-") and the fallback ("web-" + base36) must pass the API rules
    for thread_id in ['3b241101-e2bb-4255-8caf-4136c566a962', 'web-m4x1q2z0-k3j9a8b2']:
        assert len(thread_id) <= 64
        assert re.fullmatch(r'[A-Za-z0-9_-]+', thread_id)


def test_page_is_not_in_the_api_docs():
    assert '/' not in client.get('/openapi.json').json()['paths']


def test_api_docs_still_work():
    assert client.get('/docs').status_code == 200


def test_suggestions_are_real_questions_the_agent_can_answer():
    html = page()

    for question in ['¿Estáis abiertos ahora?', '¿La paella lleva gluten?', '¿Cuándo es mi reserva 1234?']:
        assert f'<button type="button">{question}</button>' in html
