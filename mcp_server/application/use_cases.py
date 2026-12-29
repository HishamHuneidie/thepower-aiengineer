"""
Restaurant use cases served by the MCP tools. Plain Python: no MCP here, so they are easy to test.
The opening rules are the ones in .docker/provision/data/horarios.txt.
"""

import re
from datetime import date, datetime, time

from mcp_server.domain.entities import Service
from mcp_server.infrastructure.reservations_repository import find_by_code

WEEKDAYS = ['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo']

LUNCH = Service('comidas', time(13, 0), time(16, 0), time(15, 30))
DINNER = Service('cenas', time(20, 0), time(23, 30), time(23, 0))


def get_reservation(code: str) -> dict:
    """Reservation by its 4-digit code, or found=False if there is none"""
    code = code.strip()
    if not re.fullmatch(r'\d{4}', code):
        raise ValueError('El código de reserva tiene 4 cifras, por ejemplo 1234.')

    reservation = find_by_code(code)
    if reservation is None:
        return {'found': False, 'code': code}

    return {
        'found': True,
        'code': reservation.code,
        'name': reservation.name,
        'date': reservation.day.isoformat(),
        'weekday': WEEKDAYS[reservation.day.weekday()],
        'time': reservation.hour.strftime('%H:%M'),
        'people': reservation.people,
        'area': reservation.area,
        'status': reservation.status,
        'notes': reservation.notes,
    }


def closed_reason(day: date) -> str | None:
    """Why the restaurant is closed all day, or None if it opens"""
    if (day.month, day.day) == (12, 25):
        return 'Cerrado el 25 de diciembre.'
    if (day.month, day.day) == (1, 1):
        return 'Cerrado el 1 de enero.'
    if day.month == 8 and day.day <= 15:
        return 'Cerrado por vacaciones del 1 al 15 de agosto.'
    if day.weekday() == 0:
        return 'Cerrado todos los lunes.'
    return None


def services_for(day: date) -> list[Service]:
    if closed_reason(day):
        return []
    # Lunch Tuesday-Sunday; dinner Tuesday-Saturday (weekday(): Monday=0 ... Sunday=6)
    return [LUNCH, DINNER] if day.weekday() <= 5 else [LUNCH]


def get_opening_status(day: date, now: datetime) -> dict:
    """Services of `day`; if `day` is today, also whether it is open right now"""
    services = services_for(day)
    status = {
        'date': day.isoformat(),
        'weekday': WEEKDAYS[day.weekday()],
        'open': bool(services),
        'closed_reason': closed_reason(day),
        'services': [
            {
                'name': s.name,
                'from': s.opens.strftime('%H:%M'),
                'to': s.closes.strftime('%H:%M'),
                'kitchen_closes': s.kitchen_closes.strftime('%H:%M'),
            }
            for s in services
        ],
        'terrace_open': bool(services) and 5 <= day.month <= 10,
    }

    if day == now.date():
        current = now.time()
        status['now'] = current.strftime('%H:%M')
        status['open_now'] = any(s.opens <= current < s.closes for s in services)

    return status
