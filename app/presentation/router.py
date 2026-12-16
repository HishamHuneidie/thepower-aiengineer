from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.application.use_cases import reply_use_case
from app.domain.entities import ReceivedMessage

router = APIRouter()


@router.get("/health")
def index():
    return JSONResponse(status_code=200, content={"message": "OK"})


@router.post("/chat")
def chat(message: ReceivedMessage):
    response = reply_use_case(message.message)

    return JSONResponse(status_code=200, content={"message": f"LLM replies -> '{response}'"})
