'''
Shared in-process helpers for the security tests: no server, no sockets, no model.

The security tests describe a program as a YAML list of blocks and then either serve it (`make_app`, `send`, `post`),
driving the FastAPI app through httpx's ASGI transport, or build it the way the CLI and library do (`local_program`).
Generation is always an `InMemoryBackend` or a subclass of it, so everything runs on any platform in the default
test run. The block constants below are the small programs most tests start from.
'''

import asyncio

import httpx
import yaml

from generative_redfoot.cli import build_app, make_dispatcher, make_program
from generative_redfoot.generation import GenerationDefaults, InMemoryBackend

# The `server` section of every test service; individual tests add limit keys to it
SERVER = {'host': '127.0.0.1', 'port': 1, 'request_body_marker': 'document_text', 'path': '/gen'}

# A model turn that contributes to the context only, and the usual "body in, model answer out" program
QUIET_MODEL = '- model: some/model\n  contribute: [context]\n'
QUIET_ECHO = '- text: "${ document_text }"\n  contribute: [context]\n' + QUIET_MODEL
FIXED_ANSWER = '- role: assistant\n  text: done\n  contribute: [context]\n'  # ends a program without a model call


def program_yaml(blocks: str, **server) -> dict:
    '''
    A PDL service program, as a mapping.

    Args:
        blocks: YAML list that becomes the program's `text`.
        server: extra or overriding keys of the `server` section.
    '''
    return {'server': {**SERVER, **server}, 'description': 'svc', 'text': yaml.safe_load(blocks)}


def make_app(blocks: str, backend=None, server=None, extensions=(), **build_args):
    '''
    Build the FastAPI app for a program.

    Args:
        blocks: YAML list that becomes the program's `text`.
        backend: generation backend; by default one that always answers 'ok'.
        server: extra `server` keys, such as the limits named in security_contract.py.
        extensions: test-only block classes to register on the dispatcher.
        build_args: passed to `build_app` (for example `base_dir`, `verbose`).
    '''
    dispatcher = make_dispatcher()
    for klass in extensions:
        dispatcher.register(klass)
    return build_app(
        program_yaml(blocks, **(server or {})), dispatcher, backend or InMemoryBackend(['ok']),
        GenerationDefaults(), {}, **build_args,
    )


def client_for(app, propagate: bool = False) -> httpx.AsyncClient:
    '''
    An httpx client wired to the app in-process.

    Args:
        app: the FastAPI app.
        propagate: False turns unhandled errors into 500 responses, as a real server's client would see them; True
            raises
            whatever escapes the app, which a real server would log, message and all.
    '''
    # By default unhandled errors become 500 responses, as the client of a real server would see them. With
    # `propagate`, anything the app lets escape raises here: a real server would log it, message and all
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=propagate)
    return httpx.AsyncClient(transport=transport, base_url='http://test')


def send(app, *requests, url='/gen', propagate=False) -> list[httpx.Response]:
    '''
    POST requests to one app, in order, and return their responses.

    Args:
        app: the FastAPI app.
        requests: one dict of httpx request arguments (`content`, `data`, `files`, `headers`) per request.
        url: path, with any query string.
        propagate: see `client_for`.
    '''

    async def go():
        async with client_for(app, propagate) as client:
            return [await client.post(url, **request) for request in requests]

    return asyncio.run(go())


def post(blocks: str, backend=None, server=None, base_dir=None, verbose=False, url='/gen', **request):
    '''
    Build a service and POST one request to it.

    Args:
        blocks, backend, server: see `make_app`.
        base_dir: directory the program may read from.
        verbose: build the service as `--verbose` would.
        url: path, with any query string.
        request: httpx request arguments.
    '''
    app = make_app(blocks, backend, server, base_dir=base_dir, verbose=verbose)
    return send(app, request, url=url)[0]


def text_body(content: str) -> dict:
    '''
    httpx arguments for a `text/plain` request.

    Args:
        content: the request body.
    '''
    return {'content': content.encode('utf-8'), 'headers': {'content-type': 'text/plain'}}


def local_program(blocks: str, context=None, base_dir=None, **options):
    '''
    A program built as the CLI and library build it (no service).

    Args:
        blocks: YAML list that becomes the program's `text`.
        context: initial evaluation environment, standing in for `-v` variables.
        base_dir: the PDL file's directory.
        options: extra `make_program` arguments, such as LIBRARY_ALLOW_ANY_PATH.
    '''
    pdl = {'description': 't', 'text': yaml.safe_load(blocks)}
    return make_program(
        pdl, make_dispatcher(), InMemoryBackend(['ok']), GenerationDefaults(), {}, context or {}, base_dir=base_dir,
        **options,
    )
