"""
Tests for the MCP server's GET /health, on the same HTTP app the server runs (no network).
"""

import asyncio

import pytest
from starlette.testclient import TestClient

from mcp_server.main import mcp


@pytest.fixture(scope='module')
def client():
    with TestClient(mcp.streamable_http_app()) as test_client:
        yield test_client


def test_health_is_ok(client):
    response = client.get('/health')

    assert response.status_code == 200
    assert response.json()['status'] == 'ok'
    assert response.json()['server'] == 'restaurante-olivo'


def test_health_lists_the_tools_the_agent_needs(client):
    # The agent's tools (app/application/tools.py) call these by name: if one is missing, /health shows it
    assert {'get_reservation', 'get_opening_status'} <= set(client.get('/health').json()['tools'])


def test_health_lists_exactly_the_registered_tools(client):
    registered = sorted(tool.name for tool in asyncio.run(mcp.list_tools()))

    assert client.get('/health').json()['tools'] == registered


def test_health_only_answers_get(client):
    assert client.post('/health').status_code == 405


def test_health_does_not_replace_the_mcp_endpoint(client):
    paths = {getattr(route, 'path', None) for route in mcp.streamable_http_app().routes}

    assert {'/mcp', '/health'} <= paths
