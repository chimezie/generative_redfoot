'''
The FastAPI service end to end: a PDL program with a `server` section is built with `build_app` and driven in-process
through httpx, with an InMemoryBackend standing in for the model. Covers request binding (raw and multipart bodies),
content-type checks and program failures. What a failure may reveal is covered in test_security_issue5.py (H3).
'''

import asyncio

import httpx
import yaml
from click.testing import CliRunner

from generative_redfoot import cli
from generative_redfoot.cli import build_app, make_dispatcher
from generative_redfoot.generation import GenerationDefaults, InMemoryBackend

LOOM = '''lang = "en"

[doc]
_ = "Summarize: {document_text}"
_m = ["document_text"]
'''


def make_client(tmp_path, body_program=None, backend=None):
    '''
    An in-process client for a small service, with the backend it uses.

    Args:
        tmp_path: where the loom is written; also the program's `base_dir`, so reads of it are contained.
        body_program: PDL text to serve instead of the default summarizing program.
        backend: generation backend; by default one that answers 'the summary'.
    '''
    loom = tmp_path / 'svc.loom.toml'
    loom.write_text(LOOM)
    pdl = body_program or f'''
server:
  host: 127.0.0.1
  port: 1
  request_body_marker: document_text
  path: /gen
  content_type: text/plain
description: svc
text:
- role: user
  read_from_wordloom: {loom}
  items: doc
  contribute: [context]
- model: some/model
'''
    backend = backend or InMemoryBackend(['the summary'])
    app = build_app(yaml.safe_load(pdl), make_dispatcher(), backend, GenerationDefaults(), {}, base_dir=tmp_path)
    # Callers inject the transport, so the app runs in-process with no server or sockets
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test'), backend


def test_text_body_is_bound_to_marker(tmp_path):
    client, backend = make_client(tmp_path)

    async def go():
        async with client:
            return await client.post('/gen', content=b'abc', headers={'content-type': 'text/plain'})

    response = asyncio.run(go())
    assert response.status_code == 200 and response.text == 'the summary'
    assert b'Summarize: abc' in bytes(backend.calls[0]['tokens'])


def test_wrong_content_type_is_415(tmp_path):
    client, _ = make_client(tmp_path)

    async def go():
        async with client:
            return await client.post('/gen', content=b'{}', headers={'content-type': 'application/json'})

    assert asyncio.run(go()).status_code == 415


def test_multipart_file_field_is_bound(tmp_path):
    client, backend = make_client(tmp_path)

    async def go():
        async with client:
            return await client.post('/gen', files={'document_text': ('x.txt', b'from file', 'text/plain')})

    assert asyncio.run(go()).status_code == 200
    assert b'Summarize: from file' in bytes(backend.calls[0]['tokens'])


def test_program_error_is_500(tmp_path):
    '''
    A program that fails (a model call with no context) yields a 500. The reason is not asserted in the body on purpose.

    Args:
        tmp_path: pytest fixture; a fresh directory for this test.
    '''
    pdl = '''
server: {host: 127.0.0.1, port: 1, request_body_marker: document_text, path: /gen}
description: svc
text:
- model: some/model
'''
    client, _ = make_client(tmp_path, body_program=pdl)

    async def go():
        async with client:
            return await client.post('/gen', content=b'abc')

    response = asyncio.run(go())
    assert response.status_code == 500  # the reason stays server-side (test_security_issue5.py, H3)


def test_wrong_content_type_is_a_problem_response_naming_the_expected_type(tmp_path):
    '''A 415 is problem+json; its detail names the operator-configured content type and nothing from the request'''
    client, _ = make_client(tmp_path)

    async def go():
        async with client:
            return await client.post('/gen', content=b'{}', headers={'content-type': 'application/json'})

    response = asyncio.run(go())
    assert response.headers['content-type'].startswith('application/problem+json')
    body = response.json()
    assert body['title'] == 'Unsupported Media Type' and body['detail'] == 'Expected text/plain'
    assert 'application/json' not in response.text


def test_framework_errors_are_problem_responses(tmp_path):
    '''An unknown path (404) and a wrong method (405, with its Allow header) are problem+json without detail'''
    client, _ = make_client(tmp_path)

    async def go():
        async with client:
            return await client.post('/elsewhere', content=b'x'), await client.get('/gen')

    missing, wrong_method = asyncio.run(go())
    assert (missing.status_code, wrong_method.status_code) == (404, 405)
    assert wrong_method.headers['allow'] == 'POST'
    for response in (missing, wrong_method):
        assert response.headers['content-type'].startswith('application/problem+json')
        assert set(response.json()) == {'type', 'title', 'status'}


def test_the_cli_serves_without_an_access_log(tmp_path, monkeypatch):
    '''
    Starting a service turns uvicorn's access log off, since that log records each request's URL and query string.

    Args:
        tmp_path: pytest fixture; holds the PDL file and the service log.
        monkeypatch: replaces the MLX backend and uvicorn.run with fakes.
    '''
    options = {}
    monkeypatch.setattr(cli, 'MLXBackend', lambda **kwargs: InMemoryBackend(['ok']))
    monkeypatch.setattr(cli.uvicorn, 'run', lambda app, **kwargs: options.update(kwargs))
    server = {'host': '127.0.0.1', 'port': 8000, 'path': '/gen', 'request_body_marker': 'body',
              'log_path': str(tmp_path / 'server.log')}
    (tmp_path / 'program.pdl').write_text(yaml.safe_dump({'server': server, 'text': ['hi']}), encoding='utf-8')

    result = CliRunner().invoke(cli.main, [str(tmp_path / 'program.pdl')])

    assert result.exit_code == 0, result.output
    assert options['access_log'] is False
