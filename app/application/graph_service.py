"""
Service that define nodes, router, tools, RAG and LLM answer orchestrator
"""

import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.domain.entities import ReceivedMessage
from app.infrastructure.connection import get_checkpointer

# configs


load_dotenv()

FAST_GEN_MODEL_ID = os.getenv('FAST_GEN_MODEL_ID')
OPENROUTER_BASE_URL = os.getenv('OPENROUTER_BASE_URL')
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')

checkpointer = get_checkpointer()


class State(TypedDict):
    thread_id: int
    messages: Annotated[list[BaseMessage], add_messages]


# Nodes


def router_node(state: State) -> State:
    """The graph gateway that routes the graph's nodes"""
    response: BaseMessage = llm.invoke(state['messages'])

    return {'messages': [response]}


def rag_node(state: State) -> State:
    pass


def answer_node(state: State) -> State:
    pass


def extract(state: State) -> str:
    return state['messages'][-1].content


# Tools


@tool
def get_reservation_info_by_id(reservation_id: int) -> None:
    """Gets reservation info by calling an MCP with the reservation ID. This tool receives an ID as argument and returns the reservation info as a dict"""
    return


# TODO: This could be replaced by a tool that calls the MCP to get the whole talk by the thread_id
@tool
def get_all_presidents_name_by_country(country_iso: str) -> None:
    """Ask for a list of presidents by country_iso. Not implemented yet."""
    return


# Build graph

llm = ChatOpenAI(model=FAST_GEN_MODEL_ID, temperature=0, base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
all_tools = [get_reservation_info_by_id, get_all_presidents_name_by_country]
llm = llm.bind_tools(all_tools)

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
    """This is the graph's gateway"""

    config = {'configurable': {'thread_id': message.thread_id}}
    response: State = graph.invoke({'messages': [message.message]}, config=config)

    return extract(response)
