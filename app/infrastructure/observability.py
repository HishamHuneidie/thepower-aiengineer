"""
LangFuse tracing: one trace per chat message, grouped by conversation (session = thread_id).

On only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (and LANGFUSE_TRACING_ENABLED is not
"false"). Without them the app works exactly the same and sends nothing.

What a trace holds:
- chat (agent): the root, with the user's question as input and the reply as output
  - the graph, through LangChain's CallbackHandler: every node, both LLM calls (model, tokens, cost) and the tools
  - rag-search (retriever) and mcp-call (span): our own functions, through `traced`
"""

import logging
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

TRACE_TAGS = ['restaurante-olivo']


def tracing_enabled() -> bool:
    """Checked on every call, so tests and environments can switch it with env vars"""
    keys_set = bool(os.getenv('LANGFUSE_PUBLIC_KEY') and os.getenv('LANGFUSE_SECRET_KEY'))
    return keys_set and os.getenv('LANGFUSE_TRACING_ENABLED', 'true').lower() != 'false'


@dataclass
class ChatTrace:
    """What the caller needs inside a traced chat: callbacks for the graph, and where to put the reply"""

    callbacks: list = field(default_factory=list)
    root: Any = None

    def finish(self, reply: str) -> None:
        if self.root is not None:
            self.root.update(output=reply)


@contextmanager
def chat_trace(thread_id: str, question: str) -> Iterator[ChatTrace]:
    """Opens the root observation of one chat message; everything inside becomes part of its trace"""
    if not tracing_enabled():
        yield ChatTrace()
        return

    from langfuse import get_client, propagate_attributes
    from langfuse.langchain import CallbackHandler

    client = get_client()
    with (
        propagate_attributes(session_id=thread_id, trace_name='chat', tags=TRACE_TAGS),
        client.start_as_current_observation(name='chat', as_type='agent', input=question) as root,
    ):
        try:
            yield ChatTrace(callbacks=[CallbackHandler()], root=root)
        except Exception as error:
            # The failed message stays visible in LangFuse, marked as an error
            root.update(level='ERROR', status_message=repr(error))
            raise


def traced(name: str, as_type: str = 'span') -> Callable:
    """Decorator: the function becomes an observation (input, output, duration) of the current trace"""

    def decorator(func: Callable) -> Callable:
        observed = None

        @wraps(func)
        def wrapper(*args, **kwargs):
            nonlocal observed
            if not tracing_enabled():
                return func(*args, **kwargs)
            if observed is None:
                from langfuse import observe

                observed = observe(func, name=name, as_type=as_type)
            return observed(*args, **kwargs)

        return wrapper

    return decorator


def flush_traces() -> None:
    """Sends the traces still in the buffer. Call it when the app stops."""
    if tracing_enabled():
        from langfuse import get_client

        get_client().shutdown()
