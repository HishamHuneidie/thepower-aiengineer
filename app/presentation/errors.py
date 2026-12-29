"""
API error responses. Every error has the same shape and never shows a traceback:
{"error": {"code": "...", "message": "..."}}
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.application.errors import ServiceUnavailableError
from app.domain.entities import MESSAGE_MAX_LENGTH

logger = logging.getLogger(__name__)

# Spanish message per (field, pydantic error type); anything else gets a generic text
VALIDATION_MESSAGES = {
    ('message', 'missing'): 'Falta el campo "message".',
    ('message', 'string_too_short'): 'El mensaje no puede estar vacío.',
    ('message', 'string_too_long'): f'El mensaje no puede superar {MESSAGE_MAX_LENGTH} caracteres.',
    ('message', 'string_type'): 'El campo "message" debe ser texto.',
    ('thread_id', 'missing'): 'Falta el campo "thread_id".',
    ('thread_id', 'string_too_short'): 'El campo "thread_id" no puede estar vacío.',
    ('thread_id', 'string_too_long'): 'El campo "thread_id" no puede superar 64 caracteres.',
    ('thread_id', 'string_pattern_mismatch'): 'El campo "thread_id" solo admite letras, números, "-" y "_".',
    ('thread_id', 'string_type'): 'El campo "thread_id" debe ser texto.',
}


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={'error': {'code': code, 'message': message}})


def validation_message(errors: list[dict]) -> str:
    texts = []
    for error in errors:
        field = str(error['loc'][-1]) if error['loc'] else ''
        texts.append(VALIDATION_MESSAGES.get((field, error['type']), 'El cuerpo de la petición no es válido.'))
    return ' '.join(dict.fromkeys(texts))  # without repeated texts, in order


async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return error_response(422, 'invalid_request', validation_message(exc.errors()))


async def on_service_unavailable(request: Request, exc: ServiceUnavailableError) -> JSONResponse:
    logger.warning('%s unavailable: %r', exc.service, exc.__cause__)
    return error_response(503, f'{exc.service}_unavailable', exc.message)


async def on_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception('Unexpected error on %s %s', request.method, request.url.path)
    return error_response(500, 'internal_error', 'Ha ocurrido un error inesperado. Inténtalo de nuevo.')


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(RequestValidationError, on_validation_error)
    app.add_exception_handler(ServiceUnavailableError, on_service_unavailable)
    app.add_exception_handler(Exception, on_unexpected_error)
