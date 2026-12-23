import app.application.graph_service as graphService
from app.application.llm_service import LLMService
from app.application.mcp_service import mcp_call_1
from app.domain.entities import ReceivedMessage

llm_service = LLMService()


def reply_use_case(message: ReceivedMessage) -> str:
    response = graphService.ask(message)

    return response


async def mcp_use_case() -> str:
    return await mcp_call_1()
