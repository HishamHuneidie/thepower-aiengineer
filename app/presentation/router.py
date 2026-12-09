import json

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.application.use_cases import mcp_use_case, reply_use_case

router = APIRouter()


@router.get("/health")
def index():
    return JSONResponse(status_code=200, content={"message": "OK"})


@router.post("/chat")
def chat():
    response = reply_use_case('')

    return JSONResponse(status_code=200, content={"message": f"LLM replies -> '{response}'"})


@router.post("/chat/mcp")
async def mcp():
    js = json.dumps(await mcp_use_case())
    return JSONResponse(status_code=200, content={"message": f"MCP replies -> '{js}'"})
