from app.application.llm_service import LLMService


llm_service = LLMService()


def reply_use_case(message: str) -> str:
    response = llm_service.reply(message)

    return response
