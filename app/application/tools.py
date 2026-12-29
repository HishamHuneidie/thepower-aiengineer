"""
Tools the router LLM can call. Each one asks the restaurant's MCP server for live data.
The docstrings are what the LLM reads to decide when to use each tool.
"""

import logging

from langchain_core.tools import tool

from app.application.mcp_service import MCPUnavailableError, call_tool

logger = logging.getLogger(__name__)

MCP_DOWN = {
    'error': 'El sistema de reservas y horarios no responde ahora mismo. '
             'Que lo intente más tarde o llame al 961 234 567.'
}


def _ask_mcp(name: str, arguments: dict) -> dict:
    """Calls the MCP; if it is down, returns an error the answer node can explain instead of crashing"""
    try:
        return call_tool(name, arguments)
    except MCPUnavailableError as error:
        logger.warning('MCP call %s failed: %s', name, error)
        return MCP_DOWN


@tool
def get_reservation(code: str) -> dict:
    """Consulta una reserva del Restaurante Olivo por su código de 4 cifras: nombre, fecha, hora,
    personas, zona y estado (confirmada o cancelada). Úsala solo si el usuario da un código de reserva."""
    return _ask_mcp('get_reservation', {'code': code})


@tool
def get_opening_status(day: str | None = None) -> dict:
    """Dice si el Restaurante Olivo abre un día concreto: servicios con sus horas, motivo si está cerrado
    y, si el día es hoy, si está abierto ahora mismo. `day` en formato AAAA-MM-DD; si se omite, es hoy.
    Úsala para preguntas como "¿abrís hoy?", "¿estáis abiertos ahora?" o "¿abrís el sábado 9?"."""
    return _ask_mcp('get_opening_status', {'day': day} if day else {})


all_tools = [get_reservation, get_opening_status]
