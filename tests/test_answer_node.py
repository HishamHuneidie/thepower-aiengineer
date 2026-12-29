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
        [tool_call('get_reservation_info_by_id', {'reservation_id': 1234}), AIMessage('borrador tras la tool')],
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
        [tool_call('get_reservation_info_by_id', {'reservation_id': 1234}), AIMessage('borrador tras la tool')],
        [AIMessage('Tu reserva...')],
    )
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Qué tiene mi reserva 1234?'))

    final_replies = [m for m in saved_messages(gs, thread) if isinstance(m, AIMessage) and not m.tool_calls]
    assert [m.content for m in final_replies] == ['Tu reserva...']


def test_tool_data_is_not_reused_in_the_next_turn(gs, fake_llms):
    _, answer = fake_llms(
        [tool_call('get_reservation_info_by_id', {'reservation_id': 1234}), AIMessage('borrador 1'), AIMessage('borrador 2')],
        [AIMessage('Tu reserva...'), AIMessage('¡De nada!')],
    )
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Qué tiene mi reserva 1234?'))
    gs.ask(ReceivedMessage(thread_id=thread, message='Gracias'))

    assert 'DATOS:\n(ninguno)' in system_prompt(answer.calls[1])
