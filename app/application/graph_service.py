"""
Service that define nodes, router, tools, RAG and LLM answer orchestrator
"""


# Nodes


def router_node():
    pass


def rag_node():
    pass


def answer_node():
    pass


# Tools


def tool_1():
    pass


def tool_2():
    pass


# Build graph


builder = None
graph = None


# Main execution


def ask(question: str):
    """This is the graph's gateway"""

    return f'You ask: {question} and graph answers: wait for me, pleas!'