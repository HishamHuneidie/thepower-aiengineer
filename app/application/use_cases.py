from app.application.llm_service import LLMService
import app.application.graph_service as graphService


llm_service = LLMService()


def reply_use_case(message: str) -> str:
    response = llm_service.reply(message)

    # It does nothing
    graphService.router_node()

    return response
