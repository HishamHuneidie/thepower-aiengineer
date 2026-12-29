"""
Reservations store. In-memory sample data (fictitious) standing in for the restaurant's booking system.
"""

from datetime import date, time

from mcp_server.domain.entities import Reservation

_RESERVATIONS = {
    r.code: r
    for r in [
        Reservation('1234', 'Laura Gómez', date(2027, 1, 9), time(21, 0), 4, 'sala', 'confirmada', 'Cumpleaños, piden una vela'),
        Reservation('2580', 'Marcos Ruiz', date(2027, 1, 3), time(14, 0), 2, 'sala', 'confirmada'),
        Reservation('7391', 'Elena Martí', date(2027, 1, 15), time(13, 30), 6, 'sala', 'cancelada'),
        Reservation('4602', 'Grupo Ferrer', date(2027, 1, 16), time(20, 30), 18, 'sala Almendro', 'confirmada', 'Menú Mediterráneo'),
    ]
}


def find_by_code(code: str) -> Reservation | None:
    return _RESERVATIONS.get(code)
