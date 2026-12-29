"""
Tests for LangFuse tracing. The "on" tests use a real LangFuse client with an in-memory exporter:
the spans are built exactly as in production, but nothing leaves the machine.
"""

import uuid

import pytest
from langchain_core.messages import AIMessage
from langfuse import Langfuse
from langfuse import LangfuseOtelSpanAttributes as Attr
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.domain.entities import ReceivedMessage
from app.infrastructure import observability
from app.infrastructure.observability import chat_trace, traced, tracing_enabled


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': f'call-{uuid.uuid4().hex[:6]}'}])


# --- Off


def test_off_without_keys(monkeypatch):
    monkeypatch.setenv('LANGFUSE_TRACING_ENABLED', 'true')
    monkeypatch.delenv('LANGFUSE_PUBLIC_KEY', raising=False)
    monkeypatch.delenv('LANGFUSE_SECRET_KEY', raising=False)

    assert tracing_enabled() is False


def test_off_when_disabled_even_with_keys(monkeypatch):
    monkeypatch.setenv('LANGFUSE_PUBLIC_KEY', 'pk-lf-test')
    monkeypatch.setenv('LANGFUSE_SECRET_KEY', 'sk-lf-test')
    monkeypatch.setenv('LANGFUSE_TRACING_ENABLED', 'false')

    assert tracing_enabled() is False


def test_off_chat_trace_adds_nothing(monkeypatch):
    monkeypatch.setenv('LANGFUSE_TRACING_ENABLED', 'false')

    with chat_trace('user-42', 'hola') as trace:
        trace.finish('respuesta')  # must not fail

    assert trace.callbacks == []
    assert trace.root is None


def test_off_traced_function_works_the_same(monkeypatch):
    monkeypatch.setenv('LANGFUSE_TRACING_ENABLED', 'false')

    @traced('dummy')
    def double(x):
        return x * 2

    assert double(21) == 42


# --- On (in-memory exporter)


TRACING_ON = {
    'LANGFUSE_PUBLIC_KEY': 'pk-lf-test',
    'LANGFUSE_SECRET_KEY': 'sk-lf-test',
    'LANGFUSE_BASE_URL': 'http://localhost:1',  # never used: the exporter is in memory
    'LANGFUSE_TRACING_ENABLED': 'true',
}


@pytest.fixture(scope='module')
def in_memory_langfuse():
    """One client for the whole module, created once. Two LangFuse details make this necessary:
    - the env vars must say "on" BEFORE the client exists (LANGFUSE_TRACING_ENABLED beats the constructor);
    - LangFuse shares one tracer per key, so a client created later would not get the spans."""
    with pytest.MonkeyPatch.context() as env:
        for key, value in TRACING_ON.items():
            env.setenv(key, value)
        exporter = InMemorySpanExporter()
        client = Langfuse(public_key='pk-lf-test', secret_key='sk-lf-test', base_url='http://localhost:1', span_exporter=exporter)
        yield client, exporter
        client.shutdown()


@pytest.fixture
def spans(monkeypatch, in_memory_langfuse):
    """Turns tracing on for one test, with the spans kept in memory. Returns a getter."""
    client, exporter = in_memory_langfuse
    for key, value in TRACING_ON.items():
        monkeypatch.setenv(key, value)
    client.flush()
    exporter.clear()

    def finished():
        client.flush()
        return exporter.get_finished_spans()

    return finished


def by_name(spans, name: str) -> list:
    return [s for s in spans if s.name == name]


def test_one_trace_per_message_with_question_reply_and_session(spans, gs, fake_llms):
    fake_llms([AIMessage('borrador')], [AIMessage('Los lunes cerramos.')])
    thread = f'test-{uuid.uuid4().hex[:8]}'

    gs.ask(ReceivedMessage(thread_id=thread, message='¿Abrís el lunes?'))

    all_spans = spans()
    [root] = by_name(all_spans, 'chat')
    assert root.attributes[Attr.OBSERVATION_TYPE] == 'agent'
    assert '¿Abrís el lunes?' in root.attributes[Attr.OBSERVATION_INPUT]
    assert 'Los lunes cerramos.' in root.attributes[Attr.OBSERVATION_OUTPUT]
    assert root.attributes[Attr.TRACE_SESSION_ID] == thread
    # Everything of this message hangs from the same trace
    assert {s.context.trace_id for s in all_spans} == {root.context.trace_id}


def test_graph_nodes_and_tools_appear_in_the_trace(spans, gs, fake_llms):
    fake_llms([tool_call('get_reservation', {'code': '1234'}), AIMessage('borrador')], [AIMessage('Tu reserva...')])

    gs.ask(ReceivedMessage(thread_id=f'test-{uuid.uuid4().hex[:8]}', message='¿Y mi reserva 1234?'))

    names = {s.name for s in spans()}
    assert {'router', 'tools', 'rag', 'answer', 'get_reservation'} <= names, names


def test_two_messages_of_a_conversation_share_the_session(spans, gs, fake_llms):
    fake_llms([AIMessage('b1'), AIMessage('b2')], [AIMessage('r1'), AIMessage('r2')])
    thread = f'test-{uuid.uuid4().hex[:8]}'

    gs.ask(ReceivedMessage(thread_id=thread, message='Hola'))
    gs.ask(ReceivedMessage(thread_id=thread, message='Gracias'))

    roots = by_name(spans(), 'chat')
    assert len(roots) == 2
    assert {r.attributes[Attr.TRACE_SESSION_ID] for r in roots} == {thread}
    assert roots[0].context.trace_id != roots[1].context.trace_id  # one trace per message


def test_traced_function_is_an_observation_inside_the_chat(spans):
    @traced('mcp-call')
    def call(name, arguments):
        return {'found': True}

    with chat_trace('user-42', 'hola') as trace:
        call('get_reservation', {'code': '1234'})
        trace.finish('ok')

    all_spans = spans()
    [root] = by_name(all_spans, 'chat')
    [child] = by_name(all_spans, 'mcp-call')
    assert child.parent.span_id == root.context.span_id
    assert '1234' in child.attributes[Attr.OBSERVATION_INPUT]
    assert 'found' in child.attributes[Attr.OBSERVATION_OUTPUT]


def test_failed_message_is_marked_as_error(spans, gs, monkeypatch):
    def broken_invoke(*args, **kwargs):
        raise RuntimeError('LLM down')

    monkeypatch.setattr(gs.graph, 'invoke', broken_invoke)

    with pytest.raises(RuntimeError):
        gs.ask(ReceivedMessage(thread_id='user-42', message='hola'))

    [root] = by_name(spans(), 'chat')
    assert root.attributes[Attr.OBSERVATION_LEVEL] == 'ERROR'
    assert 'LLM down' in root.attributes[Attr.OBSERVATION_STATUS_MESSAGE]


def test_flush_on_shutdown_does_nothing_when_off(monkeypatch):
    import langfuse

    def no_client(*args, **kwargs):
        raise AssertionError('tracing is off: no LangFuse client must be created')

    monkeypatch.setenv('LANGFUSE_TRACING_ENABLED', 'false')
    monkeypatch.setattr(langfuse, 'get_client', no_client)

    observability.flush_traces()


def test_flush_on_shutdown_sends_pending_traces_when_on(spans):
    with chat_trace('user-42', 'hola') as trace:
        trace.finish('ok')

    observability.flush_traces()

    assert by_name(spans(), 'chat')
