"""
Tests for the router: which path the graph takes depending on what the router LLM decides.
"""

import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


def new_thread() -> str:
    return f'test-{uuid.uuid4().hex[:8]}'


def tool_call(*calls: tuple[str, dict]) -> AIMessage:
    return AIMessage(content='', tool_calls=[
        {'name': name, 'args': args, 'id': f'call-{uuid.uuid4().hex[:6]}'} for name, args in calls
    ])


def path(gs, question: str, thread: str | None = None) -> list[str]:
    """Nodes the graph visits, in order"""
    config = {'configurable': {'thread_id': thread or new_thread()}}
    return [node for update in gs.graph.stream({'messages': [question]}, config=config, stream_mode='updates') for node in update]


def test_no_tool_goes_to_rag_then_answer(gs, fake_llms):
    fake_llms([AIMessage('borrador')], [AIMessage('r')])

    assert path(gs, '¿La paella lleva gluten?') == ['router', 'rag', 'answer']


def test_tool_call_goes_to_tools_and_back_to_the_router(gs, fake_llms, fake_mcp):
    fake_llms([tool_call(('get_reservation', {'code': '1234'})), AIMessage('borrador')], [AIMessage('r')])

    assert path(gs, '¿Cuándo es mi reserva 1234?') == ['router', 'tools', 'router', 'rag', 'answer']
    assert fake_mcp.calls == [('get_reservation', {'code': '1234'})]


def test_two_tools_in_one_message_run_both(gs, fake_llms, fake_mcp):
    fake_llms([
        tool_call(('get_reservation', {'code': '1234'}), ('get_opening_status', {'day': '2027-01-09'})),
        AIMessage('borrador'),
    ], [AIMessage('r')])

    assert path(gs, '¿Mi reserva 1234 cae en un día que abrís?') == ['router', 'tools', 'router', 'rag', 'answer']
    assert sorted(name for name, _ in fake_mcp.calls) == ['get_opening_status', 'get_reservation']


def test_tools_one_after_the_other(gs, fake_llms, fake_mcp):
    # The router may need a second tool after seeing the first result
    fake_llms([
        tool_call(('get_reservation', {'code': '1234'})),
        tool_call(('get_opening_status', {'day': '2027-01-09'})),
        AIMessage('borrador'),
    ], [AIMessage('r')])

    assert path(gs, '¿Abrís el día de mi reserva 1234?') == ['router', 'tools', 'router', 'tools', 'router', 'rag', 'answer']
    assert [name for name, _ in fake_mcp.calls] == ['get_reservation', 'get_opening_status']


def test_unknown_tool_does_not_crash_the_graph(gs, fake_llms, fake_mcp):
    fake_llms([tool_call(('book_a_flight', {})), AIMessage('borrador')], [AIMessage('Solo puedo ayudar con el restaurante.')])

    assert path(gs, 'Resérvame un vuelo') == ['router', 'tools', 'router', 'rag', 'answer']
    assert fake_mcp.calls == []


def test_router_sees_the_system_prompt_and_the_whole_conversation(gs, fake_llms):
    router, _ = fake_llms([AIMessage('b1'), AIMessage('b2')], [AIMessage('¡Hola, Hisham!'), AIMessage('r2')])
    thread = new_thread()

    path(gs, 'Me llamo Hisham', thread)
    path(gs, '¿Cómo me llamo?', thread)

    system, *conversation = router.calls[1]
    assert isinstance(system, SystemMessage)
    assert [(type(m), m.content) for m in conversation] == [
        (HumanMessage, 'Me llamo Hisham'),
        (AIMessage, '¡Hola, Hisham!'),
        (HumanMessage, '¿Cómo me llamo?'),
    ]


def test_router_prompt_explains_both_tools(gs):
    prompt = gs.router_system_prompt().content

    assert 'get_reservation' in prompt
    assert 'get_opening_status' in prompt
    assert 'AAAA-MM-DD' in prompt
