from fastapi import FastAPI

from app.presentation.errors import register_error_handlers
from app.presentation.router import router

app = FastAPI(title="M21-P20 · Agentic chat")
app.include_router(router)
register_error_handlers(app)
