from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.application.use_cases import reply_use_case
from app.domain.entities import ChatReply, ReceivedMessage

router = APIRouter()


@router.get("/health")
def index():
    return JSONResponse(status_code=200, content={"message": "OK"})


# Sync on purpose: FastAPI runs it in a worker thread, so the sync graph (and the MCP client inside
# its tools, which starts its own event loop) never blocks the server's event loop.
# Errors (422, 503, 500) are turned into JSON by app/presentation/errors.py
@router.post("/chat", response_model=ChatReply)
def chat(message: ReceivedMessage) -> ChatReply:
    reply = reply_use_case(message)

    return ChatReply(thread_id=message.thread_id, reply=reply)
