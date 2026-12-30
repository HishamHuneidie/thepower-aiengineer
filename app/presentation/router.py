from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse

from app.application.use_cases import reply_use_case
from app.domain.entities import MESSAGE_MAX_LENGTH, ChatReply, ReceivedMessage

router = APIRouter()

CHAT_PAGE = Path(__file__).parent / 'static' / 'index.html'


def chat_page() -> str:
    """The chat page, read on every visit (editing it needs no restart).
    Its max length comes from the same constant the API validates with."""
    return CHAT_PAGE.read_text(encoding='utf-8').replace('{{MESSAGE_MAX_LENGTH}}', str(MESSAGE_MAX_LENGTH))


# The demo's web chat: one HTML page with no build step, which only calls POST /chat
@router.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    return HTMLResponse(chat_page())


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
