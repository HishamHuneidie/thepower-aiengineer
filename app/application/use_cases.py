import app.application.graph_service as graphService
from app.domain.entities import ReceivedMessage


def reply_use_case(message: ReceivedMessage) -> str:
    response = graphService.ask(message)

    return response
