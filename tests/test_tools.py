"""
Tests for the graph tools (they call the MCP), the MCP client and the router prompt.
"""

import asyncio
import uuid

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from app.application import mcp_service, tools
from app.domain.entities import ReceivedMessage


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': f'call-{uuid.uuid4().hex[:6]}'}])


# --- Graph tools -> MCP


def test_get_reservation_asks_the_mcp_with_the_code(fake_mcp):
    result = tools.get_reservation.invoke({'code': '1234'})

    assert fake_mcp.calls == [('get_reservation', {'code': '1234'})]
    assert result['found'] is True


def test_get_opening_status_with_a_date(fake_mcp):
    tools.get_opening_status.invoke({'day': '2027-01-09'})

    assert fake_mcp.calls == [('get_opening_status', {'day': '2027-01-09'})]


def test_get_opening_status_without_date_means_today(fake_mcp):
    tools.get_opening_status.invoke({})

    assert fake_mcp.calls == [('get_opening_status', {})]


@pytest.mark.parametrize('tool', [tools.get_reservation, tools.get_opening_status])
def test_mcp_down_returns_a_friendly_error_instead_of_crashing(fake_mcp, tool):
    fake_mcp.down = True

    result = tool.invoke({'code': '1234'} if tool is tools.get_reservation else {})

    assert result == tools.MCP_DOWN


def test_router_llm_knows_the_real_tools(gs):
    assert [t.name for t in tools.all_tools] == ['get_reservation', 'get_opening_status']


# --- Through the graph


def test_mcp_result_reaches_the_answer_prompt(gs, fake_llms, fake_mcp):
    _, answer = fake_llms([tool_call('get_reservation', {'code': '1234'}), AIMessage('borrador')], [AIMessage('Tu reserva es el sábado.')])

    reply = gs.ask(ReceivedMessage(thread_id=f'test-{uuid.uuid4().hex[:8]}', message='¿Cuándo es mi reserva 1234?'))

    assert reply == 'Tu reserva es el sábado.'
    assert fake_mcp.calls == [('get_reservation', {'code': '1234'})]
    assert 'Laura Gómez' in answer.calls[0][0].content


def test_mcp_down_reaches_the_answer_as_an_error(gs, fake_llms, fake_mcp):
    fake_mcp.down = True
    _, answer = fake_llms([tool_call('get_opening_status', {}), AIMessage('borrador')], [AIMessage('No puedo consultarlo ahora.')])
    thread = f'test-{uuid.uuid4().hex[:8]}'

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Estáis abiertos ahora?'))

    tool_message = next(m for m in gs.graph.get_state({'configurable': {'thread_id': thread}}).values['messages'] if isinstance(m, ToolMessage))
    assert 'no responde' in tool_message.content
    assert 'no responde' in answer.calls[0][0].content


def test_router_gets_todays_date_but_it_is_not_saved(gs, fake_llms, monkeypatch):
    router, _ = fake_llms([AIMessage('borrador')], [AIMessage('r')])
    thread = f'test-{uuid.uuid4().hex[:8]}'

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Abrís mañana?'))

    system = router.calls[0][0]
    assert isinstance(system, SystemMessage)
    assert gs.datetime.now(gs.TIMEZONE).date().isoformat() in system.content
    saved = gs.graph.get_state({'configurable': {'thread_id': thread}}).values['messages']
    assert not any(isinstance(m, SystemMessage) for m in saved)


# --- MCP client errors


class BrokenClient:
    def __init__(self, url):
        pass

    async def __aenter__(self):
        raise ConnectionError('connection refused')

    async def __aexit__(self, *exc):
        return False


def test_client_connection_error_becomes_mcp_unavailable(monkeypatch):
    monkeypatch.setattr(mcp_service, 'Client', BrokenClient)

    with pytest.raises(mcp_service.MCPUnavailableError, match='connection refused'):
        mcp_service.call_tool('get_reservation', {'code': '1234'})


def test_client_timeout_becomes_mcp_unavailable(monkeypatch):
    async def slow_call(name, arguments):
        await asyncio.sleep(5)

    monkeypatch.setattr(mcp_service, '_call_tool', slow_call)
    monkeypatch.setattr(mcp_service, 'MCP_TIMEOUT', 0.05)

    with pytest.raises(mcp_service.MCPUnavailableError):
        mcp_service.call_tool('get_reservation', {'code': '1234'})
