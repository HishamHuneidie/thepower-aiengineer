import openai
import psycopg

import app.application.graph_service as graphService
from app.application.errors import ServiceUnavailableError
from app.domain.entities import ReceivedMessage

# The MCP needs nothing here: its tools already turn an MCP failure into a friendly answer (app/application/tools.py)


def reply_use_case(message: ReceivedMessage) -> str:
    try:
        return graphService.ask(message)
    except openai.APIError as error:  # connection, time-out, rate limit, wrong key, provider 5xx...
        raise ServiceUnavailableError(
            'llm', 'El asistente no puede responder ahora mismo. Inténtalo de nuevo en unos minutos.'
        ) from error
    except psycopg.Error as error:  # Supabase down, connection lost, pool exhausted...
        raise ServiceUnavailableError(
            'database', 'No se puede acceder a la conversación ahora mismo. Inténtalo de nuevo en unos minutos.'
        ) from error
