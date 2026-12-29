from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator

MESSAGE_MAX_LENGTH = 2000


class ReceivedMessage(BaseModel):
    # Conversation id: letters, digits, "-" and "_" only (it is the memory key in the checkpointer)
    thread_id: str = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    message: str = Field(min_length=1, max_length=MESSAGE_MAX_LENGTH)

    @field_validator('message', mode='before')
    @classmethod
    def strip_message(cls, value):
        # "   " counts as empty: the check of min_length runs after this
        return value.strip() if isinstance(value, str) else value


class ChatReply(BaseModel):
    thread_id: str
    reply: str


@dataclass
class Document:
    topic: str
    path: str
    content: str
    id: UUID = field(default_factory=uuid4)

    def name(self):
        return self.path.split('/')[-1]


@dataclass
class Chunk:
    content: str
    embedding: list[float]
    document: Document
    id: UUID = field(default_factory=uuid4)


@dataclass
class Message:
    author: Literal['user', 'agent']
    context: list[Chunk] = field(default_factory=list)
    text: str | None = None
    id: UUID = field(default_factory=uuid4)
