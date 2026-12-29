"""
Tests for the HTTP API: input validation and error responses.
The graph is replaced per test, so no LLM, database or MCP is needed.
"""

import httpx
import openai
import psycopg
import psycopg_pool
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.application import use_cases
from app.domain.entities import MESSAGE_MAX_LENGTH
from app.main import app

# raise_server_exceptions=False: see the 500 response the user would get, instead of the exception
client = TestClient(app, raise_server_exceptions=False)

REQUEST = httpx.Request('POST', 'https://openrouter.ai/api/v1/chat/completions')


def body(message='¿Abrís el lunes?', thread_id='user-42') -> dict:
    return {'thread_id': thread_id, 'message': message}


@pytest.fixture
def graph_replies(monkeypatch):
    """Replaces graph_service.ask: records what it receives and returns a fixed reply"""
    received = []

    def fake_ask(message):
        received.append(message)
        return 'Los lunes cerramos.'

    monkeypatch.setattr(use_cases.graphService, 'ask', fake_ask)
    return received


def graph_raises(monkeypatch, error: Exception):
    def fake_ask(message):
        raise error

    monkeypatch.setattr(use_cases.graphService, 'ask', fake_ask)


def assert_error(response, status: int, code: str, text: str):
    assert response.status_code == status
    error = response.json()['error']
    assert error['code'] == code
    assert text in error['message']


# --- Happy path


def test_health():
    assert client.get('/health').json() == {'message': 'OK'}


def test_chat_returns_thread_and_reply(graph_replies):
    response = client.post('/chat', json=body())

    assert response.status_code == 200
    assert response.json() == {'thread_id': 'user-42', 'reply': 'Los lunes cerramos.'}


def test_message_is_trimmed_before_reaching_the_graph(graph_replies):
    client.post('/chat', json=body(message='   ¿Abrís el lunes?  \n'))

    assert graph_replies[0].message == '¿Abrís el lunes?'


def test_message_at_max_length_is_accepted(graph_replies):
    assert client.post('/chat', json=body(message='a' * MESSAGE_MAX_LENGTH)).status_code == 200


# --- Validation (422)


@pytest.mark.parametrize('message', ['', '   ', '\n\t'])
def test_empty_message(graph_replies, message):
    assert_error(client.post('/chat', json=body(message=message)), 422, 'invalid_request', 'no puede estar vacío')
    assert graph_replies == []  # the graph is never called


def test_too_long_message(graph_replies):
    response = client.post('/chat', json=body(message='a' * (MESSAGE_MAX_LENGTH + 1)))

    assert_error(response, 422, 'invalid_request', f'no puede superar {MESSAGE_MAX_LENGTH} caracteres')


def test_message_must_be_text(graph_replies):
    assert_error(client.post('/chat', json=body(message=123)), 422, 'invalid_request', 'debe ser texto')


def test_missing_thread_id(graph_replies):
    assert_error(client.post('/chat', json={'message': 'hola'}), 422, 'invalid_request', 'Falta el campo "thread_id"')


def test_missing_message(graph_replies):
    assert_error(client.post('/chat', json={'thread_id': 'user-42'}), 422, 'invalid_request', 'Falta el campo "message"')


@pytest.mark.parametrize('thread_id', ['', 'con espacios', 'user/42', 'a' * 65])
def test_invalid_thread_id(graph_replies, thread_id):
    assert_error(client.post('/chat', json=body(thread_id=thread_id)), 422, 'invalid_request', 'thread_id')


def test_body_that_is_not_json():
    response = client.post('/chat', content='hola', headers={'Content-Type': 'application/json'})

    assert_error(response, 422, 'invalid_request', 'no es válido')


def test_both_fields_wrong_lists_both_problems(graph_replies):
    response = client.post('/chat', json={'message': ''})

    message = response.json()['error']['message']
    assert 'thread_id' in message and 'vacío' in message


# --- External services down (503)


@pytest.mark.parametrize('error', [
    openai.APIConnectionError(request=REQUEST),
    openai.APITimeoutError(request=REQUEST),
    openai.RateLimitError('rate limit', response=httpx.Response(429, request=REQUEST), body=None),
    openai.AuthenticationError('bad key', response=httpx.Response(401, request=REQUEST), body=None),
    openai.InternalServerError('provider down', response=httpx.Response(502, request=REQUEST), body=None),
])
def test_llm_down(monkeypatch, error):
    graph_raises(monkeypatch, error)

    assert_error(client.post('/chat', json=body()), 503, 'llm_unavailable', 'no puede responder ahora mismo')


@pytest.mark.parametrize('error', [psycopg.OperationalError('connection lost'), psycopg_pool.PoolTimeout('no connection')])
def test_database_down(monkeypatch, error):
    graph_raises(monkeypatch, error)

    assert_error(client.post('/chat', json=body()), 503, 'database_unavailable', 'No se puede acceder a la conversación')


# --- Anything else (500, without details)


def test_unexpected_error_hides_the_details(monkeypatch):
    graph_raises(monkeypatch, RuntimeError('secret internal detail'))

    response = client.post('/chat', json=body())

    assert_error(response, 500, 'internal_error', 'error inesperado')
    assert 'secret internal detail' not in response.text
    assert 'Traceback' not in response.text


# --- Graph output edge cases


@pytest.mark.parametrize(('content', 'expected'), [
    ('  Hola  ', 'Hola'),
    ('', None),
    ('   ', None),
    ([{'type': 'text', 'text': 'Ho'}, {'type': 'text', 'text': 'la'}], 'Hola'),
])
def test_extract_reply(gs, content, expected):
    state = {'messages': [HumanMessage('hola'), AIMessage(content=content)]}

    assert gs.extract(state) == (expected or gs.EMPTY_REPLY)


def test_llm_calls_have_a_timeout(gs):
    assert gs.llm_settings['timeout'] == gs.LLM_TIMEOUT > 0
    assert gs.llm_settings['max_retries'] == gs.LLM_MAX_RETRIES
