"""
Tests for the answer node and the memory: the graph runs end to end with fake LLMs and in-RAM memory.
"""

import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.domain.entities import ReceivedMessage


def new_thread() -> str:
    return f'test-{uuid.uuid4().hex[:8]}'


def saved_messages(gs, thread_id: str) -> list:
    return gs.graph.get_state({'configurable': {'thread_id': thread_id}}).values['messages']


def system_prompt(call: list) -> str:
    """The system message the answer LLM received in one call."""
    assert isinstance(call[0], SystemMessage)
    return call[0].content


def data_section(call: list) -> str:
    """Only the DATOS part of the answer prompt (the rules above it also mention the labels)."""
    return system_prompt(call).split('DATOS:\n', 1)[1]


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': f'call-{uuid.uuid4().hex[:6]}'}])


def test_returns_the_answer_llm_reply(gs, fake_llms):
    fake_llms([AIMessage('borrador del router')], [AIMessage('respuesta final')])

    reply = gs.ask(ReceivedMessage(thread_id=new_thread(), message='hola'))

    assert reply == 'respuesta final'


def test_router_draft_is_removed_from_memory(gs, fake_llms):
    fake_llms([AIMessage('borrador del router')], [AIMessage('respuesta final')])
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='hola'))

    messages = saved_messages(gs, thread)
    assert [type(m) for m in messages] == [HumanMessage, AIMessage]
    assert messages[-1].content == 'respuesta final'
    assert all(m.content != 'borrador del router' for m in messages)


def test_memory_keeps_previous_turns_for_the_same_thread(gs, fake_llms):
    _, answer = fake_llms(
        [AIMessage('borrador 1'), AIMessage('borrador 2')],
        [AIMessage('¡Hola, Hisham!'), AIMessage('Te llamas Hisham.')],
    )
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='Me llamo Hisham'))
    reply = gs.ask(ReceivedMessage(thread_id=thread, message='¿Cómo me llamo?'))

    assert reply == 'Te llamas Hisham.'
    # Second call: the answer LLM saw the first turn (question and final reply), with no drafts.
    conversation = [m.content for m in answer.calls[1][1:]]
    assert conversation == ['Me llamo Hisham', '¡Hola, Hisham!', '¿Cómo me llamo?']


def test_memory_is_separate_per_thread(gs, fake_llms):
    _, answer = fake_llms(
        [AIMessage('borrador 1'), AIMessage('borrador 2')],
        [AIMessage('¡Hola, Hisham!'), AIMessage('No sé cómo te llamas.')],
    )

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='Me llamo Hisham'))
    gs.ask(ReceivedMessage(thread_id=new_thread(), message='¿Cómo me llamo?'))

    conversation = [m.content for m in answer.calls[1][1:]]
    assert conversation == ['¿Cómo me llamo?']


def test_without_data_the_prompt_says_none(gs, fake_llms):
    _, answer = fake_llms([AIMessage('borrador')], [AIMessage('No lo sé.')])

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='¿A qué hora abrís el sábado?'))

    assert 'DATOS:\n(ninguno)' in system_prompt(answer.calls[0])


def test_rag_context_reaches_the_answer_prompt(gs, fake_llms, fake_search):
    _, answer = fake_llms([AIMessage('borrador')], [AIMessage('Abrimos a las 13:00.')])
    fake_search.results = [{'content': 'Comidas de martes a domingo de 13:00 a 16:00', 'path': 'horarios.txt', 'distance': 0.3}]

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='¿A qué hora abrís?'))

    assert 'Comidas de martes a domingo de 13:00 a 16:00' in system_prompt(answer.calls[0])


def test_tool_result_reaches_the_answer_prompt_and_not_the_conversation(gs, fake_llms):
    _, answer = fake_llms(
        [tool_call('get_reservation', {'code': '1234'}), AIMessage('borrador tras la tool')],
        [AIMessage('Tu reserva...')],
    )
    thread = new_thread()

    reply = gs.ask(ReceivedMessage(thread_id=thread, message='¿Qué tiene mi reserva 1234?'))

    assert reply == 'Tu reserva...'
    tool_message = next(m for m in saved_messages(gs, thread) if isinstance(m, ToolMessage))
    assert tool_message.content in system_prompt(answer.calls[0])
    # Tool-call messages travel only as DATOS, never as conversation turns.
    conversation = answer.calls[0][1:]
    assert [type(m) for m in conversation] == [HumanMessage]


def test_tool_flow_keeps_one_final_reply_in_memory(gs, fake_llms):
    fake_llms(
        [tool_call('get_reservation', {'code': '1234'}), AIMessage('borrador tras la tool')],
        [AIMessage('Tu reserva...')],
    )
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Qué tiene mi reserva 1234?'))

    final_replies = [m for m in saved_messages(gs, thread) if isinstance(m, AIMessage) and not m.tool_calls]
    assert [m.content for m in final_replies] == ['Tu reserva...']


def test_tool_result_of_this_question_is_labelled_as_such(gs, fake_llms):
    _, answer = fake_llms([tool_call('get_reservation', {'code': '1234'}), AIMessage('b')], [AIMessage('r')])

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='¿Qué tiene mi reserva 1234?'))

    assert '[Consulta de esta pregunta: get_reservation]' in data_section(answer.calls[0])
    assert '[Consulta anterior' not in data_section(answer.calls[0])


def test_tool_data_of_an_earlier_question_reaches_the_next_answer(gs, fake_llms):
    # "¿A qué hora es mi reserva 1234?" and then "¿Y para cuántas personas es?": the router does not call
    # the tool again (it sees the result in the history), so the answer needs the earlier result.
    _, answer = fake_llms(
        [tool_call('get_reservation', {'code': '1234'}), AIMessage('borrador 1'), AIMessage('borrador 2')],
        [AIMessage('A las 21:00.'), AIMessage('Para 4 personas.')],
    )
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='¿A qué hora es mi reserva 1234?'))
    gs.ask(ReceivedMessage(thread_id=thread, message='¿Y para cuántas personas es?'))

    prompt = data_section(answer.calls[1])
    assert '[Consulta anterior: get_reservation]' in prompt
    assert 'Laura Gómez' in prompt
    assert '[Consulta de esta pregunta' not in prompt


def test_failed_tool_result_of_an_earlier_question_is_left_out(gs, fake_llms, fake_mcp):
    _, answer = fake_llms(
        [tool_call('get_reservation', {'code': '1234'}), AIMessage('b1'), AIMessage('b2')],
        [AIMessage('El sistema no responde.'), AIMessage('r2')],
    )
    thread = new_thread()
    fake_mcp.down = True

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Y mi reserva 1234?'))
    fake_mcp.down = False
    gs.ask(ReceivedMessage(thread_id=thread, message='¿Tenéis terraza?'))

    assert 'no responde ahora mismo' in system_prompt(answer.calls[0])  # this question: the error is shown
    assert 'no responde ahora mismo' not in system_prompt(answer.calls[1])  # next question: left out
    assert 'DATOS:\n(ninguno)' in system_prompt(answer.calls[1])


def test_only_the_last_earlier_tool_results_are_kept(gs, fake_llms, monkeypatch):
    monkeypatch.setattr(gs, 'PREVIOUS_TOOL_RESULTS', 2)
    codes = ['1111', '2222', '3333']
    router_replies = []
    for code in codes:
        router_replies += [tool_call('get_reservation', {'code': code}), AIMessage('b')]
    _, answer = fake_llms(router_replies + [AIMessage('b')], [AIMessage('r')] * 4)
    thread = new_thread()

    for code in codes:
        gs.ask(ReceivedMessage(thread_id=thread, message=f'¿Y la reserva {code}?'))
    gs.ask(ReceivedMessage(thread_id=thread, message='Gracias'))

    assert data_section(answer.calls[3]).count('[Consulta anterior: get_reservation]') == 2


def test_prompts_ask_for_the_code_when_it_is_missing(gs):
    # Router: without a code it must not call get_reservation; answer: it asks for the code instead
    assert 'Sin código no la uses' in gs.router_system_prompt().content
    assert 'pídeles su código de reserva de 4 cifras' in gs.ANSWER_SYSTEM_PROMPT


def test_answer_prompt_asks_for_plain_text(gs):
    # The web chat draws replies as plain text: "**4 personas**" would show the asterisks
    assert 'sin Markdown' in gs.ANSWER_SYSTEM_PROMPT


def test_answer_prompt_knows_today(gs, fake_llms):
    # Without it the answer LLM turns "el sábado que viene" into its own guess, not the tool's date
    _, answer = fake_llms([AIMessage('b')], [AIMessage('r')])

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='hola'))

    assert f"Hoy es {gs.today()['weekday']} {gs.today()['date']}" in system_prompt(answer.calls[0])
