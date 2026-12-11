'''
The FastAPI layer of the PDL editor: a thin shell over `specs`, `convert`, `validate` and `files`.

The editor has no login and can write files, so it is meant for the local machine.  Two checks keep other web pages
the user has open from using it: requests must name an expected `Host` (which defeats DNS rebinding), and anything
with a body must be `application/json`, which a foreign page cannot send without a CORS preflight that is never
granted.  Errors are `application/problem+json` and say nothing about the server's internals: a refusal's `detail`
explains it in terms of the user's own request, and an unexpected failure gets only an incident id, which the log
records with the exception type and stack frames (never the message, which could quote a file).
'''

import json
import logging
from collections.abc import Mapping
from http import HTTPStatus
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from generative_redfoot.editor import specs
from generative_redfoot.editor.convert import (
    ConvertError,
    dump_yaml,
    has_comments,
    load_yaml,
    workspace_to_program,
    yaml_to_workspace,
)
from generative_redfoot.editor.files import MAX_FILE_BYTES, FileError, FileStore, version_of
from generative_redfoot.editor.validate import check
from generative_redfoot.service_utils import PROBLEM_JSON, install_problem_handlers, problem_response

STATIC_DIR = Path(__file__).parent / 'static'
LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')
MAX_BODY_BYTES = 4 * MAX_FILE_BYTES  # a workspace is wordier than the YAML it stands for
SECURITY_HEADERS = {
    # Blockly injects its own style sheet; scripts only ever come from this server
    'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:",
    'X-Content-Type-Options': 'nosniff',
    'Cache-Control': 'no-store',
}

logger = logging.getLogger(__name__)


def problem(status: int, detail: str, **extra) -> JSONResponse:
    '''
    An RFC 9457 problem response for a refused request, with the standard title for its status.

    Args:
        status: the HTTP status
        detail: what was wrong with the request, in the user's terms (never server internals)
        extra: extension members, such as `blockId` for the block to mark
    '''
    body = {'type': 'about:blank', 'title': HTTPStatus(status).phrase, 'status': status, 'detail': detail, **extra}
    return JSONResponse(body, status_code=status, media_type=PROBLEM_JSON)


def _host_name(header: str) -> str:
    '''The host of a `Host` header without its port; IPv6 addresses come in brackets'''
    if header.startswith('['):
        return header[1:].partition(']')[0].lower()
    return header.partition(':')[0].lower()


async def _json_body(request: Request) -> Mapping:
    '''The request's JSON object, refusing other content types and oversized bodies'''
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'application/json':
        raise FileError('send application/json', 415)
    received = bytearray()
    async for chunk in request.stream():
        received += chunk
        if len(received) > MAX_BODY_BYTES:
            raise FileError('the request is too large', 413)
    try:
        body = json.loads(received)
    except (ValueError, RecursionError) as exc:
        raise FileError('the request body is not valid JSON') from exc
    if not isinstance(body, Mapping):
        raise FileError('the request body must be a JSON object')
    return body


def build_editor_app(root, dispatcher, allowed_hosts=LOCAL_HOSTS) -> FastAPI:
    '''
    Create the editor application.

    Args:
        root: the directory whose PDL files may be listed, opened and saved
        dispatcher: the ParseDispatcher (with any extensions) that decides which blocks exist and validates programs
        allowed_hosts: `Host` header names to answer; None answers any, for a deliberately exposed server

    Raises specs.EditorDeclarationError when a block class's `EDITOR` attribute is malformed.
    '''
    catalog = specs.catalog(dispatcher)  # checks every EDITOR declaration before anything is served
    store = FileStore(root)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    install_problem_handlers(app)  # the framework's own errors (unknown path, wrong method) are problem+json too

    @app.middleware('http')
    async def guard(request: Request, call_next):
        if allowed_hosts is not None and _host_name(request.headers.get('host', '')) not in allowed_hosts:
            return problem(403, 'unexpected Host header')
        try:
            response = await call_next(request)
        except Exception as exc:  # noqa: BLE001 (the client gets an incident id; the log gets type and frames)
            response = problem_response(logger, uuid4(), exc)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.exception_handler(FileError)
    async def file_error(request: Request, exc: FileError):
        return problem(exc.status, str(exc))

    @app.exception_handler(ConvertError)
    async def convert_error(request: Request, exc: ConvertError):
        return problem(422, str(exc), blockId=exc.block_id)

    def converted(state) -> tuple[str, list]:
        '''The YAML for workspace state and the problems found in it'''
        program = workspace_to_program(state, dispatcher)
        issues = [
            {'path': i.path, 'message': i.message, 'blockId': i.block_id, 'severity': i.severity}
            for i in check(program, dispatcher)
        ]
        return dump_yaml(program.data), issues

    def opened(text: str) -> dict:
        '''The workspace for a file's text, with its problems'''
        state = yaml_to_workspace(text, dispatcher)
        return {'workspace': state, 'issues': converted(state)[1], 'comments': has_comments(text)}

    @app.get('/')
    async def index():
        return FileResponse(STATIC_DIR / 'index.html')

    @app.get('/api/blocks')
    async def blocks():
        return {
            'blocks': specs.block_definitions(catalog),
            'toolbox': specs.toolbox(catalog),
            'programType': specs.PROGRAM_TYPE,
            'rows': specs.row_keys(catalog),
            'optional': specs.optional_inputs(catalog),
        }

    @app.get('/api/files')
    async def list_files():
        return {'root': store.root.name, 'files': store.list()}

    @app.get('/api/files/{name:path}')
    async def open_file(name: str):
        text = store.read(name)
        return {'path': name, 'version': version_of(text), **opened(text)}

    @app.put('/api/files/{name:path}')
    async def save_file(name: str, request: Request):
        '''
        Save workspace state as a PDL file.  `version` is the opened file's version, or null for a new file.  The
        response's `text` is the YAML of the workspace; `written` is false when the file already held that program.
        '''
        body = await _json_body(request)
        version = body.get('version')
        if version is not None and not isinstance(version, str):
            raise FileError('version must be a string or null')
        text, issues = converted(body.get('workspace'))
        if version is not None:
            current = store.read(name)
            # Nothing changed in the program: leave the file alone, so its comments and layout survive
            if version_of(current) == version and _same_program(current, text):
                return {'path': name, 'version': version, 'text': text, 'issues': issues, 'written': False}
        version = store.write(name, text, version)
        return {'path': name, 'version': version, 'text': text, 'issues': issues, 'written': True}

    @app.post('/api/to-yaml')
    async def to_yaml(request: Request):
        text, issues = converted((await _json_body(request)).get('workspace'))
        return {'text': text, 'issues': issues}

    @app.post('/api/to-blocks')
    async def to_blocks(request: Request):
        text = (await _json_body(request)).get('text')
        if not isinstance(text, str):
            raise FileError('text must be a string')
        return opened(text)

    app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')
    return app


def _same_program(current: str, new: str) -> bool:
    '''Whether two PDL texts hold the same program, key order included'''
    try:
        return dump_yaml(load_yaml(current)) == new
    except (ConvertError, RecursionError):
        return False
