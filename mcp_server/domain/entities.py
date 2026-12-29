from dataclasses import dataclass
from datetime import date, time
from typing import Literal


@dataclass(frozen=True)
class Reservation:
    code: str  # 4 digits, as the restaurant gives it to the customer
    name: str
    day: date
    hour: time
    people: int
    area: Literal['sala', 'terraza', 'sala Almendro']
    status: Literal['confirmada', 'cancelada']
    notes: str = ''


@dataclass(frozen=True)
class Service:
    name: Literal['comidas', 'cenas']
    opens: time
    closes: time
    kitchen_closes: time
