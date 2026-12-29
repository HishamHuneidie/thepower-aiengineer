from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.infrastructure.observability import flush_traces
from app.presentation.errors import register_error_handlers
from app.presentation.router import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    flush_traces()  # on shutdown, send the LangFuse traces still in the buffer


app = FastAPI(title="M21-P20 · Agentic chat", lifespan=lifespan)
app.include_router(router)
register_error_handlers(app)
