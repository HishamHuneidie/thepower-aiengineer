"""
Tests for the memory window: the LLMs only see the last MEMORY_MAX_TURNS questions,
while the checkpointer keeps the whole conversation.
"""

import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.domain.entities import ReceivedMessage


def new_thread() -> str:
    return f'test-{uuid.uuid4().hex[:8]}'


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': f'call-{uuid.uuid4().hex[:6]}'}])


def humans(messages: list) -> list[str]:
    return [m.content for m in messages if isinstance(m, HumanMessage)]


@pytest.fixture
def window(gs, monkeypatch):
    """Sets the memory window to N questions for one test"""
    def set_window(turns: int):
        monkeypatch.setattr(gs, 'MEMORY_MAX_TURNS', turns)
    return set_window


# --- recent()


def test_short_conversation_is_sent_whole(gs, window):
    window(3)
    messages = [HumanMessage('a'), AIMessage('1'), HumanMessage('b')]

    assert gs.recent(messages) == messages


def test_long_conversation_keeps_the_last_questions_with_their_replies(gs, window):
    window(2)
    messages = [HumanMessage('a'), AIMessage('1'), HumanMessage('b'), AIMessage('2'), HumanMessage('c')]

    assert [m.content for m in gs.recent(messages)] == ['b', '2', 'c']


def test_the_cut_never_splits_a_tool_call_from_its_result(gs, window):
    window(1)
    call = tool_call('get_reservation', {'code': '1234'})
    result = ToolMessage('{"found": true}', tool_call_id=call.tool_calls[0]['id'], name='get_reservation')
    messages = [HumanMessage('a'), AIMessage('1'), HumanMessage('¿Mi reserva 1234?'), call, result]

    kept = gs.recent(messages)

    assert kept == [messages[2], call, result]


def test_window_of_one_keeps_only_the_current_question(gs, window):
    window(1)
    messages = [HumanMessage('a'), AIMessage('1'), HumanMessage('b')]

    assert [m.content for m in gs.recent(messages)] == ['b']


# --- In the graph


def test_router_sees_only_the_last_questions(gs, fake_llms, window):
    window(2)
    router, _ = fake_llms([AIMessage('b')] * 4, [AIMessage(f'r{i}') for i in range(4)])
    thread = new_thread()

    for question in ['uno', 'dos', 'tres', 'cuatro']:
        gs.ask(ReceivedMessage(thread_id=thread, message=question))

    system, *seen = router.calls[3]
    assert isinstance(system, SystemMessage)
    assert humans(seen) == ['tres', 'cuatro']
    assert [m.content for m in seen] == ['tres', 'r2', 'cuatro']


def test_answer_llm_sees_only_the_last_questions(gs, fake_llms, window):
    window(2)
    _, answer = fake_llms([AIMessage('b')] * 4, [AIMessage(f'r{i}') for i in range(4)])
    thread = new_thread()

    for question in ['uno', 'dos', 'tres', 'cuatro']:
        gs.ask(ReceivedMessage(thread_id=thread, message=question))

    assert [m.content for m in answer.calls[3][1:]] == ['tres', 'r2', 'cuatro']


def test_the_database_keeps_the_whole_conversation(gs, fake_llms, window):
    window(1)
    fake_llms([AIMessage('b')] * 3, [AIMessage(f'r{i}') for i in range(3)])
    thread = new_thread()

    for question in ['uno', 'dos', 'tres']:
        gs.ask(ReceivedMessage(thread_id=thread, message=question))

    saved = gs.graph.get_state({'configurable': {'thread_id': thread}}).values['messages']
    assert [m.content for m in saved] == ['uno', 'r0', 'dos', 'r1', 'tres', 'r2']


def test_tool_results_outside_the_window_are_not_reused(gs, fake_llms, window):
    window(2)
    _, answer = fake_llms(
        [tool_call('get_reservation', {'code': '1234'}), AIMessage('b')] + [AIMessage('b')] * 2,
        [AIMessage('r')] * 3,
    )
    thread = new_thread()

    for question in ['¿Mi reserva 1234?', 'Gracias', '¿Tenéis terraza?']:
        gs.ask(ReceivedMessage(thread_id=thread, message=question))

    assert '[Consulta anterior' in answer.calls[1][0].content.split('DATOS:\n', 1)[1]  # inside the window
    assert '[Consulta anterior' not in answer.calls[2][0].content.split('DATOS:\n', 1)[1]  # out of it


def test_cut_conversation_with_tools_reaches_the_router_well_formed(gs, fake_llms, window):
    # Every ToolMessage the router gets must come after the AIMessage that asked for it
    window(1)
    router, _ = fake_llms(
        [tool_call('get_reservation', {'code': '1234'}), AIMessage('b'), tool_call('get_opening_status', {'day': None}), AIMessage('b')],
        [AIMessage('r1'), AIMessage('r2')],
    )
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Mi reserva 1234?'))
    gs.ask(ReceivedMessage(thread_id=thread, message='¿Abrís ahora?'))

    for call in router.calls:
        asked = set()
        for m in call:
            if isinstance(m, AIMessage):
                asked |= {c['id'] for c in m.tool_calls}
            if isinstance(m, ToolMessage):
                assert m.tool_call_id in asked
    assert humans(router.calls[-1]) == ['¿Abrís ahora?']


def test_invalid_window_is_rejected_at_startup(monkeypatch):
    import importlib

    from app.application import graph_service

    monkeypatch.setenv('MEMORY_MAX_TURNS', '0')
    with pytest.raises(ValueError, match='MEMORY_MAX_TURNS'):
        importlib.reload(graph_service)
    monkeypatch.setenv('MEMORY_MAX_TURNS', '10')
    importlib.reload(graph_service)
