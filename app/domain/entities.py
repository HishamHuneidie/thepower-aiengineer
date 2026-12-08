from dataclasses import dataclass, field
from uuid import UUID, uuid4


class Document:
    id: UUID = field(default_factory=uuid4)
    path: str
    content: str

    def name(self):
        return self.path.split('/')[-1]


class Chunk:
    id: UUID = field(default_factory=uuid4)
    content: str
    embedding: list[float]
    document: Document


class Message:
    author: Literal['user', 'agent']
    context: list[Chunk] = []
    text: str | None = None
    id: UUID = field(default_factory=uuid4)
