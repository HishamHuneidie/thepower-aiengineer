from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel


class ReceivedMessage(BaseModel):
    thread_id: str
    message: str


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
