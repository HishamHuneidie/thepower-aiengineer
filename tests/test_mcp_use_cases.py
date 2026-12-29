"""
Tests for the MCP server use cases: reservations by code and opening status.
The rules come from .docker/provision/data/horarios.txt.
"""

from datetime import date, datetime

import pytest

from mcp_server.application import use_cases

# A Tuesday at 14:00, used as "now" unless a test needs another moment
TUESDAY_LUNCH = datetime(2027, 1, 5, 14, 0)


def services(day: date) -> list[str]:
    return [s['name'] for s in use_cases.get_opening_status(day, TUESDAY_LUNCH)['services']]


# --- Reservations


def test_existing_reservation_returns_its_data():
    result = use_cases.get_reservation('1234')

    assert result['found'] is True
    assert result['date'] == '2027-01-09'
    assert result['weekday'] == 'sábado'
    assert result['time'] == '21:00'
    assert result['people'] == 4
    assert result['status'] == 'confirmada'


def test_cancelled_reservation_says_so():
    assert use_cases.get_reservation('7391')['status'] == 'cancelada'


def test_unknown_code_is_not_found():
    assert use_cases.get_reservation('9999') == {'found': False, 'code': '9999'}


def test_code_with_spaces_is_accepted():
    assert use_cases.get_reservation(' 1234 ')['found'] is True


@pytest.mark.parametrize('code', ['123', '12345', 'abcd', '', '12 34'])
def test_code_must_have_four_digits(code):
    with pytest.raises(ValueError, match='4 cifras'):
        use_cases.get_reservation(code)


# --- Opening status


def test_monday_is_closed():
    status = use_cases.get_opening_status(date(2027, 1, 4), TUESDAY_LUNCH)

    assert status['open'] is False
    assert status['weekday'] == 'lunes'
    assert status['closed_reason'] == 'Cerrado todos los lunes.'
    assert status['services'] == []


@pytest.mark.parametrize('day', [date(2027, 1, 5), date(2027, 1, 8), date(2027, 1, 9)])  # Tuesday, Friday, Saturday
def test_tuesday_to_saturday_have_lunch_and_dinner(day):
    assert services(day) == ['comidas', 'cenas']


def test_sunday_has_only_lunch():
    assert services(date(2027, 1, 10)) == ['comidas']


def test_service_hours_and_kitchen_close():
    lunch, dinner = use_cases.get_opening_status(date(2027, 1, 5), TUESDAY_LUNCH)['services']

    assert (lunch['from'], lunch['to'], lunch['kitchen_closes']) == ('13:00', '16:00', '15:30')
    assert (dinner['from'], dinner['to'], dinner['kitchen_closes']) == ('20:00', '23:30', '23:00')


@pytest.mark.parametrize(('day', 'reason'), [
    (date(2027, 12, 25), 'Cerrado el 25 de diciembre.'),
    (date(2027, 1, 1), 'Cerrado el 1 de enero.'),
    (date(2027, 8, 1), 'Cerrado por vacaciones del 1 al 15 de agosto.'),
    (date(2027, 8, 15), 'Cerrado por vacaciones del 1 al 15 de agosto.'),
])
def test_fixed_closing_days(day, reason):
    status = use_cases.get_opening_status(day, TUESDAY_LUNCH)

    assert status['open'] is False
    assert status['closed_reason'] == reason


def test_opens_again_after_august_15():
    assert use_cases.get_opening_status(date(2027, 8, 17), TUESDAY_LUNCH)['open'] is True  # a Tuesday


def test_terrace_only_from_may_to_october():
    assert use_cases.get_opening_status(date(2027, 6, 1), TUESDAY_LUNCH)['terrace_open'] is True
    assert use_cases.get_opening_status(date(2027, 1, 5), TUESDAY_LUNCH)['terrace_open'] is False


def test_other_day_has_no_open_now():
    status = use_cases.get_opening_status(date(2027, 1, 9), TUESDAY_LUNCH)

    assert 'open_now' not in status


@pytest.mark.parametrize(('hour', 'minute', 'open_now'), [
    (12, 59, False), (13, 0, True), (15, 59, True), (16, 0, False),
    (19, 59, False), (20, 0, True), (23, 29, True), (23, 30, False),
])
def test_open_now_today(hour, minute, open_now):
    now = datetime(2027, 1, 5, hour, minute)  # a Tuesday

    status = use_cases.get_opening_status(now.date(), now)

    assert status['now'] == f'{hour:02d}:{minute:02d}'
    assert status['open_now'] is open_now


def test_open_now_is_false_on_a_closed_day():
    now = datetime(2027, 1, 4, 14, 0)  # Monday at lunch time

    assert use_cases.get_opening_status(now.date(), now)['open_now'] is False
