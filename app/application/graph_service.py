"""
Service that define nodes, router, tools, RAG and LLM answer orchestrator
"""

import json
import os
from datetime import datetime
from typing import Annotated, TypedDict
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.application.tools import all_tools
from app.domain.entities import ReceivedMessage
from app.infrastructure.connection import get_checkpointer
from app.infrastructure.observability import chat_trace
from app.infrastructure.vector_store import search_chunks

# configs


load_dotenv()

FAST_GEN_MODEL_ID = os.getenv('FAST_GEN_MODEL_ID')
GEN_MODEL_ID = os.getenv('GEN_MODEL_ID')
OPENROUTER_BASE_URL = os.getenv('OPENROUTER_BASE_URL')
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')
# RAG: how many chunks at most, and how far (cosine distance, 0 = identical) a chunk can be to count.
# Measured on the real data:
# - 0.75: restaurant questions land at 0.30-0.62 for the best chunk (useful secondary chunks up to ~0.74);
#   off-topic ones ("¿quién ganó el mundial?") at 0.75-0.87.
# - 8: chunks are short (300 chars), and the one holding the answer often ranks 6th-7th.
RAG_TOP_K = int(os.getenv('RAG_TOP_K', '8'))
RAG_MAX_DISTANCE = float(os.getenv('RAG_MAX_DISTANCE', '0.75'))
# LLM: max seconds per call and retries on network errors, so a slow provider cannot hang a request
LLM_TIMEOUT = float(os.getenv('LLM_TIMEOUT', '30'))
LLM_MAX_RETRIES = int(os.getenv('LLM_MAX_RETRIES', '1'))

# Tool results of earlier questions the answer node still sees: a reservation looked up before
# answers "¿y para cuántas personas era?" without asking the MCP again
PREVIOUS_TOOL_RESULTS = 5
# Memory sent to the LLMs: only the last N questions, each with its tool calls and its reply.
# Supabase keeps the whole conversation; this only bounds the prompt (cost, latency, context limit).
MEMORY_MAX_TURNS = int(os.getenv('MEMORY_MAX_TURNS', '10'))
if MEMORY_MAX_TURNS < 1:
    raise ValueError(f'MEMORY_MAX_TURNS must be 1 or more (got {MEMORY_MAX_TURNS})')

EMPTY_REPLY = 'Perdona, no he podido generar una respuesta. ¿Puedes repetir la pregunta?'

TIMEZONE = ZoneInfo('Europe/Madrid')
WEEKDAYS = ['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo']

checkpointer = get_checkpointer()

# The router LLM only decides whether a tool is needed; its text reply is a draft that answer_node replaces.
# It gets today's date so it can turn "mañana" or "el sábado" into the YYYY-MM-DD the tools expect.
ROUTER_SYSTEM_PROMPT = """Eres el asistente del Restaurante Olivo. Hoy es {weekday} {date} y son las {time} (hora de Madrid).

Decide si necesitas una tool:
- get_reservation: el usuario pregunta por su reserva y su código de 4 cifras está en este mensaje o antes en la conversación. Sin código no la uses: otro paso se lo pedirá.
- get_opening_status: el usuario pregunta si abrimos un día concreto (hoy, mañana, el sábado, una fecha) o si estamos abiertos ahora. Pasa la fecha como AAAA-MM-DD.
- Si una consulta anterior de la conversación dio error, vuelve a llamar a la tool.
Para cualquier otra pregunta no uses tools: otro paso buscará la información en los documentos del restaurante."""

ANSWER_SYSTEM_PROMPT = """Eres el asistente del Restaurante Olivo. Hoy es {weekday} {date} y son las {time} (hora de Madrid).
Respondes en español, de forma breve y amable,
en texto plano: sin Markdown (nada de **negritas**, # títulos ni tablas), porque el chat lo muestra tal cual.

Reglas:
- Para datos del restaurante (horarios, carta, precios, alérgenos, reservas, grupos, ubicación) usa SOLO los DATOS que vienen abajo.
- Los DATOS pueden traer fragmentos que no tienen que ver con la pregunta: ignóralos.
- Si los DATOS no contienen la respuesta, di que no lo sabes y sugiere llamar al 961 234 567. No inventes nada.
- Las consultas al sistema de reservas y horarios vienen como [Consulta de esta pregunta: ...] o [Consulta anterior: ...]. Las anteriores valen para datos que no cambian, como una reserva; para saber si estamos abiertos ahora usa solo una consulta de esta pregunta.
- Si preguntan por su reserva y en los DATOS no hay ninguna consulta de reserva, pídeles su código de reserva de 4 cifras (no les mandes llamar por eso).
- Los fragmentos de documentos empiezan con [Fuente: archivo]. Si usas alguno, termina con una línea "Fuente: archivo" (los archivos usados, separados por comas).
- Para saludos, agradecimientos o charla, responde con naturalidad sin necesitar DATOS.
- Si te preguntan algo que no tiene que ver con el restaurante (deportes, cultura general...), di amablemente que solo puedes ayudar con temas del Restaurante Olivo.

DATOS:
{data}"""


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    context: list[str]  # Fragments found by the rag node in this turn


# Nodes


def today() -> dict:
    """Today's date for the prompts: both LLMs need it ("el sábado que viene" is a different day each week)"""
    now = datetime.now(TIMEZONE)
    return {'weekday': WEEKDAYS[now.weekday()], 'date': now.date().isoformat(), 'time': now.strftime('%H:%M')}


def router_system_prompt() -> SystemMessage:
    return SystemMessage(ROUTER_SYSTEM_PROMPT.format(**today()))


def recent(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The last MEMORY_MAX_TURNS questions and everything after each one. Cutting right at a question
    never leaves a tool result without the tool call that asked for it (the API rejects that)."""
    questions = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(questions) <= MEMORY_MAX_TURNS:
        return messages
    return messages[questions[-MEMORY_MAX_TURNS]:]


def router_node(state: State) -> State:
    """The graph gateway: the LLM decides whether a tool is needed (tools_condition reads its tool_calls)"""
    # The system prompt is not saved in memory: it is rebuilt each turn with the current date
    response: BaseMessage = llm.invoke([router_system_prompt(), *recent(state['messages'])])

    return {'messages': [response]}


def rag_node(state: State) -> State:
    """Finds the document fragments closest to the user's last question"""
    question = next(m.content for m in reversed(state['messages']) if isinstance(m, HumanMessage))
    chunks = search_chunks(question, limit=RAG_TOP_K, max_distance=RAG_MAX_DISTANCE)

    # Always returns `context`, even empty: otherwise the previous turn's context would stay in memory
    return {'context': [f"[Fuente: {chunk['path']}]\n{chunk['content']}" for chunk in chunks]}


def failed(message: ToolMessage) -> bool:
    """A tool result that is an error, like {"error": "El sistema de reservas... no responde"}"""
    try:
        result = json.loads(message.content)
    except (TypeError, ValueError):
        return False
    return isinstance(result, dict) and 'error' in result


def tool_data(history: list[BaseMessage], last_question: int) -> list[str]:
    """Tool results for DATOS: all of this question, plus the last good ones of earlier questions"""
    current = [m for m in history[last_question:] if isinstance(m, ToolMessage)]
    earlier = [m for m in history[:last_question] if isinstance(m, ToolMessage) and not failed(m)]

    return ([f'[Consulta anterior: {m.name}]\n{m.content}' for m in earlier[-PREVIOUS_TOOL_RESULTS:]]
            + [f'[Consulta de esta pregunta: {m.name}]\n{m.content}' for m in current])


def answer_node(state: State) -> State:
    """Writes the final reply from the DATOS: tool results and this turn's RAG context"""
    messages = state['messages']

    # Router reached here without asking for a tool, so its last message is a draft reply.
    # It is replaced by the final answer so the memory keeps one reply per question.
    draft = messages[-1]
    removals = [RemoveMessage(id=draft.id)] if isinstance(draft, AIMessage) and not draft.tool_calls else []
    history = recent(messages[:-1] if removals else messages)

    # DATOS = tool results (this question's and earlier good ones) + this turn's RAG context
    last_question = max(i for i, m in enumerate(history) if isinstance(m, HumanMessage))
    data = tool_data(history, last_question) + (state.get('context') or [])

    # Plain conversation (user questions and final replies): tool-call messages stay out,
    # their results already travel inside the system prompt as DATOS.
    conversation = [m for m in history if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]

    system = SystemMessage(ANSWER_SYSTEM_PROMPT.format(**today(), data='\n---\n'.join(data) or '(ninguno)'))
    response = answer_llm.invoke([system, *conversation])

    return {'messages': [*removals, response]}


def extract(state: State) -> str:
    """Text of the final reply; a fixed sentence if the LLM returned nothing"""
    content = state['messages'][-1].content
    if isinstance(content, list):  # some providers return content blocks instead of a string
        content = ''.join(block.get('text', '') if isinstance(block, dict) else str(block) for block in content)
    return content.strip() or EMPTY_REPLY


# Build graph

llm_settings = {
    'temperature': 0,
    'base_url': OPENROUTER_BASE_URL,
    'api_key': OPENROUTER_API_KEY,
    'timeout': LLM_TIMEOUT,
    'max_retries': LLM_MAX_RETRIES,
}
llm = ChatOpenAI(model=FAST_GEN_MODEL_ID, **llm_settings)
llm = llm.bind_tools(all_tools)
# Answer model: no tools, only writes. Uses the stronger model because it is the reply the user reads.
answer_llm = ChatOpenAI(model=GEN_MODEL_ID, **llm_settings)

builder = StateGraph(State)

builder.add_node('router', router_node)
builder.add_node('tools', ToolNode(all_tools))
builder.add_node('rag', rag_node)
builder.add_node('answer', answer_node)

builder.add_conditional_edges('router', tools_condition, {
    'tools': 'tools',
    END: 'rag',
})

builder.add_edge(START, 'router')
builder.add_edge('tools', 'router')
builder.add_edge('rag', 'answer')
builder.add_edge('answer', END)

graph = builder.compile(checkpointer=checkpointer)


# Main execution


def ask(message: ReceivedMessage) -> str:
    """This is the graph's gateway. Each call is one LangFuse trace (when tracing is on)."""

    with chat_trace(message.thread_id, message.message) as trace:
        config = {'configurable': {'thread_id': message.thread_id}, 'callbacks': trace.callbacks}
        response: State = graph.invoke({'messages': [message.message]}, config=config)
        reply = extract(response)
        trace.finish(reply)

    return reply
