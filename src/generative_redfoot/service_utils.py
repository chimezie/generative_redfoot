'''
Helpers shared by the services: the error a request's own data causes, and RFC 9457 problem responses.

A problem response names nothing from the request or the exception message, only an incident id that the same log
record carries with the exception type and stack frames, so an operator can find the failure without the response (or
the log) exposing request data.  Errors the framework raises itself (a malformed form, an unknown path or method) are
answered the same way, with the standard title for their status and no detail.
'''

import traceback
from http import HTTPStatus

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

PROBLEM_JSON = 'application/problem+json'


class ClientInputError(ValueError):
    '''A failure caused by the request's own data; a service answers it with a 400'''


def problem(status: int, *, incident=None, detail: str | None = None, headers=None) -> JSONResponse:
    '''
    An RFC 9457 problem+json response with the standard title for `status`.

    Args:
        status: the HTTP status
        incident: the request's id, given as the response's `instance` when known
        detail: operator-written text only (e.g. the configured content type); never request data or exception text
        headers: extra response headers (e.g. `Allow` for a 405)
    '''
    body = {'type': 'about:blank', 'title': HTTPStatus(status).phrase, 'status': status}
    if detail:
        body['detail'] = detail
    if incident is not None:
        body['instance'] = f'urn:uuid:{incident}'
    return JSONResponse(body, status_code=status, media_type=PROBLEM_JSON, headers=headers)


def install_problem_handlers(app: FastAPI) -> None:
    '''Answer the framework's own HTTP and validation errors with problem+json, dropping their detail text'''

    async def http_error(request, exc: StarletteHTTPException):
        return problem(exc.status_code, headers=getattr(exc, 'headers', None))

    async def validation_error(request, exc: RequestValidationError):
        return problem(422)

    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(RequestValidationError, validation_error)


def problem_response(logger, incident, exc: Exception, status=500) -> JSONResponse:
    '''
    Log a failure by incident id and return the problem+json response for it.

    Args:
        logger: where to record the exception type and stack frames (never its message)
        incident: the request's unique id, echoed as the response's `instance`
        exc: the exception that ended the request
        status: the HTTP status to answer with
    '''
    frames = ''.join(traceback.format_list(traceback.extract_tb(exc.__traceback__)))
    logger.error('Request %s failed: %s\n%s', incident, type(exc).__qualname__, frames)
    return problem(status, incident=incident)
