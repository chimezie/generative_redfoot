'''
Helpers shared by the services: the error a request's own data causes, and RFC 9457 problem responses.

A problem response names nothing from the request or the exception message, only an incident id that the same log
record carries with the exception type and stack frames, so an operator can find the failure without the response (or
the log) exposing request data.
'''

import traceback

from fastapi.responses import JSONResponse


class ClientInputError(ValueError):
    '''A failure caused by the request's own data; a service answers it with a 400'''


def problem_response(logger, incident, exc: Exception, status=500, title='Internal Server Error') -> JSONResponse:
    '''
    Log a failure by incident id and return the problem+json response for it.

    Args:
        logger: where to record the exception type and stack frames (never its message)
        incident: the request's unique id, echoed as the response's `instance`
        exc: the exception that ended the request
        status: the HTTP status to answer with
        title: the status's standard title
    '''
    frames = ''.join(traceback.format_list(traceback.extract_tb(exc.__traceback__)))
    logger.error('Request %s failed: %s\n%s', incident, type(exc).__qualname__, frames)
    return JSONResponse(
        {'type': 'about:blank', 'title': title, 'status': status, 'instance': f'urn:uuid:{incident}'},
        status_code=status, media_type='application/problem+json',
    )
