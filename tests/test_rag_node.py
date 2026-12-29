"""
Tests for the rag node: what it searches, how it formats the fragments and how they reach the answer.
The PGVector search is faked (see conftest.py), so these tests need no model and no database.
"""

import uuid

from langchain_core.messages import AIMessage, SystemMessage

from app.domain.entities import ReceivedMessage


def new_thread() -> str:
    return f'test-{uuid.uuid4().hex[:8]}'


def system_prompt(call: list) -> str:
    assert isinstance(call[0], SystemMessage)
    return call[0].content


def chunk(content: str, path: str, distance: float = 0.3) -> dict:
    return {'content': content, 'path': path, 'distance': distance}


def test_searches_with_the_last_user_question(gs, fake_llms, fake_search):
    fake_llms([AIMessage('borrador 1'), AIMessage('borrador 2')], [AIMessage('r1'), AIMessage('r2')])
    thread = new_thread()

    gs.ask(ReceivedMessage(thread_id=thread, message='Hola'))
    gs.ask(ReceivedMessage(thread_id=thread, message='¿Cuánto cuesta la paella?'))

    assert fake_search.calls[-1]['question'] == '¿Cuánto cuesta la paella?'


def test_uses_configured_limit_and_threshold(gs, fake_llms, fake_search):
    fake_llms([AIMessage('borrador')], [AIMessage('r')])

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='¿Abrís los lunes?'))

    assert fake_search.calls[0]['limit'] == gs.RAG_TOP_K
    assert fake_search.calls[0]['max_distance'] == gs.RAG_MAX_DISTANCE


def test_fragments_carry_their_source(gs, fake_llms, fake_search):
    fake_llms([AIMessage('borrador')], [AIMessage('r')])
    fake_search.results = [chunk('Paella valenciana 17,50 €', 'carta.txt'), chunk('La paella no lleva gluten', 'alergenos.txt')]
    config = {'configurable': {'thread_id': new_thread()}}

    state = gs.graph.invoke({'messages': ['¿Cuánto cuesta la paella?']}, config=config)

    assert state['context'] == [
        '[Fuente: carta.txt]\nPaella valenciana 17,50 €',
        '[Fuente: alergenos.txt]\nLa paella no lleva gluten',
    ]


def test_all_fragments_reach_the_answer_prompt_in_order(gs, fake_llms, fake_search):
    _, answer = fake_llms([AIMessage('borrador')], [AIMessage('r')])
    fake_search.results = [chunk('primero', 'carta.txt'), chunk('segundo', 'alergenos.txt')]

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='¿Cuánto cuesta la paella?'))

    prompt = system_prompt(answer.calls[0])
    assert prompt.index('[Fuente: carta.txt]\nprimero') < prompt.index('[Fuente: alergenos.txt]\nsegundo')


def test_no_results_means_no_data(gs, fake_llms, fake_search):
    _, answer = fake_llms([AIMessage('borrador')], [AIMessage('No lo sé.')])
    fake_search.results = []

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='¿Quién ganó el mundial?'))

    assert 'DATOS:\n(ninguno)' in system_prompt(answer.calls[0])


def test_previous_turn_fragments_are_not_reused(gs, fake_llms, fake_search):
    _, answer = fake_llms([AIMessage('borrador 1'), AIMessage('borrador 2')], [AIMessage('r1'), AIMessage('r2')])
    thread = new_thread()

    fake_search.results = [chunk('Paella valenciana 17,50 €', 'carta.txt')]
    gs.ask(ReceivedMessage(thread_id=thread, message='¿Cuánto cuesta la paella?'))
    fake_search.results = []
    gs.ask(ReceivedMessage(thread_id=thread, message='Gracias'))

    assert 'Paella valenciana' not in system_prompt(answer.calls[1])
    assert 'DATOS:\n(ninguno)' in system_prompt(answer.calls[1])


def test_tool_results_and_fragments_reach_the_answer_together(gs, fake_llms, fake_search):
    tool_call = AIMessage(content='', tool_calls=[{'name': 'get_reservation_info_by_id', 'args': {'reservation_id': 1234}, 'id': 'c1'}])
    _, answer = fake_llms([tool_call, AIMessage('borrador')], [AIMessage('r')])
    fake_search.results = [chunk('Cancelación gratuita hasta 24 horas antes', 'reservas.txt')]

    gs.ask(ReceivedMessage(thread_id=new_thread(), message='Quiero cancelar mi reserva 1234'))

    prompt = system_prompt(answer.calls[0])
    assert '[Fuente: reservas.txt]\nCancelación gratuita hasta 24 horas antes' in prompt
    assert 'DATOS:\n(ninguno)' not in prompt
