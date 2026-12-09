import app.application.graph_service as graphService
from app.application.llm_service import LLMService
from app.application.mcp_service import cambur

llm_service = LLMService()


def reply_use_case(message: str) -> str:
    response = llm_service.reply(message)

    # It does nothing
    graphService.router_node()

    return response


async def mcp_use_case() -> str:
    return await cambur()
