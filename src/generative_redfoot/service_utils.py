import traceback

from fastapi.responses import JSONResponse

class ClientInputError(ValueError):
    '''A failure caused by the request's own data; a service answers it with a 400'''


def problem_response(logger, incident, exc: Exception, status=500, title='Internal Server Error') -> JSONResponse:
    '''Return a JSONResponse object that cpatures the issue'''
    frames = ''.join(traceback.format_list(traceback.extract_tb(exc.__traceback__)))
    logger.error('Request %s failed: %s\n%s', incident, type(exc).__qualname__, frames)
    return JSONResponse(
        {'type': 'about:blank', 'title': title, 'status': status, 'instance': f'urn:uuid:{incident}'},
        status_code=status, media_type='application/problem+json',
    )