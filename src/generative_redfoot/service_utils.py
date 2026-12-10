'''
Helpers shared by the services: the error a request's own data causes, and RFC 9457 problem responses.

A problem response names nothing from the request or the exception message, only an incident id that the same log
record carries with the exception type and stack frames, so an operator can find the failure without the response (or
the log) exposing request data.  Errors the framework raises itself (a malformed form, an unknown path or method) are
answered the same way, with the standard title for their status and no detail.

`BodySizeLimit` is the ASGI middleware that enforces a service's `max_request_bytes` (limits.py) on the bytes actually
received, so a chunked body with no Content-Length is capped too.
'''

import traceback
from http import HTTPStatus

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

PROBLEM_JSON = 'application/problem+json'


class RequestTooLarge(Exception):  # noqa: N818 (an ASGI signal, caught by BodySizeLimit)
    '''Raised from the wrapped `receive` once a body passes the limit'''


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


class BodySizeLimit:
    '''
    ASGI middleware answering 413 for a request body larger than `max_bytes`, declared or streamed.

    Args:
        app: the ASGI app to wrap
        max_bytes: the largest body accepted
    '''

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        declared = dict(scope.get('headers') or []).get(b'content-length', b'')
        if declared.isdigit() and int(declared) > self.max_bytes:  # refuse before reading anything
            return await problem(413)(scope, receive, send)
        received = 0
        response_started = False

        async def counting_receive():
            nonlocal received
            message = await receive()
            if message['type'] == 'http.request':
                received += len(message.get('body', b''))
                if received > self.max_bytes:
                    raise RequestTooLarge
            return message

        async def watching_send(message):
            nonlocal response_started
            response_started = response_started or message['type'] == 'http.response.start'
            await send(message)

        try:
            await self.app(scope, counting_receive, watching_send)
        except RequestTooLarge:
            if not response_started:
                await problem(413)(scope, receive, send)
