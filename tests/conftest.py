"""
Shared test setup: the graph runs without network and without Supabase.

- Memory: an in-RAM checkpointer replaces PostgresSaver.
- LLMs: each test swaps the router and answer models for scripted fakes.
- RAG: the PGVector search is always replaced by a fake (no embeddings model, no DB).
- MCP: the graph tools always talk to a fake MCP (no server needed).
"""

import os

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

# Must happen before graph_service is imported: it builds the LLM clients and the checkpointer on import.
os.environ.setdefault('OPENROUTER_API_KEY', 'test-key')
os.environ.setdefault('OPENROUTER_BASE_URL', 'http://localhost')
os.environ.setdefault('FAST_GEN_MODEL_ID', 'fake-fast')
os.environ.setdefault('GEN_MODEL_ID', 'fake-gen')
# Tests never send traces, even if .env has LangFuse keys (test_observability.py turns it on with an in-memory exporter)
os.environ['LANGFUSE_TRACING_ENABLED'] = 'false'

from app.infrastructure import connection

connection.get_checkpointer = lambda: InMemorySaver()

from app.application import graph_service, tools
from app.application.mcp_service import MCPUnavailableError


class FakeLLM:
    """Returns scripted replies in order and records the messages it received on each call."""

    def __init__(self, replies: list[AIMessage]):
        self.replies = list(replies)
        self.calls: list[list] = []

    def __call__(self, messages):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        # A fresh copy each time: the graph assigns ids to messages and must not share objects.
        return reply.model_copy()

    def as_runnable(self):
        return RunnableLambda(self)


class FakeSearch:
    """Stands in for vector_store.search_chunks: returns `results` and records every call."""

    def __init__(self):
        self.results: list[dict] = []
        self.calls: list[dict] = []

    def __call__(self, question: str, limit: int, max_distance: float) -> list[dict]:
        self.calls.append({'question': question, 'limit': limit, 'max_distance': max_distance})
        return self.results


@pytest.fixture(autouse=True)
def fake_search(monkeypatch):
    """Every test gets a fake RAG search with no results; set `fake_search.results` to return chunks."""
    search = FakeSearch()
    monkeypatch.setattr(graph_service, 'search_chunks', search)
    return search


class FakeMCP:
    """Stands in for mcp_service.call_tool: answers per tool name and records every call.
    Set `down = True` to simulate the MCP server being unreachable."""

    def __init__(self):
        self.responses: dict[str, dict] = {
            'get_reservation': {'found': True, 'code': '1234', 'name': 'Laura Gómez', 'date': '2027-01-09', 'time': '21:00'},
            'get_opening_status': {'date': '2027-01-09', 'weekday': 'sábado', 'open': True},
        }
        self.calls: list[tuple[str, dict]] = []
        self.down = False

    def __call__(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        if self.down:
            raise MCPUnavailableError('fake: MCP down')
        return self.responses[name]


@pytest.fixture(autouse=True)
def fake_mcp(monkeypatch):
    """Every test gets a fake MCP server behind the graph tools"""
    mcp = FakeMCP()
    monkeypatch.setattr(tools, 'call_tool', mcp)
    return mcp


@pytest.fixture
def gs():
    """The graph_service module, already wired to the in-RAM memory."""
    return graph_service


@pytest.fixture
def fake_llms(monkeypatch, gs):
    """Installs fake router and answer LLMs. Usage: router, answer = fake_llms([...], [...])"""

    def install(router_replies: list[AIMessage], answer_replies: list[AIMessage]):
        router, answer = FakeLLM(router_replies), FakeLLM(answer_replies)
        monkeypatch.setattr(gs, 'llm', router.as_runnable())
        monkeypatch.setattr(gs, 'answer_llm', answer.as_runnable())
        return router, answer

    return install
