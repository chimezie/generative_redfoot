'''The editor's HTTP API, run in-process.'''

import asyncio

import httpx
import pytest

from generative_redfoot.cli import make_dispatcher
from generative_redfoot.editor import app as editor_app
from generative_redfoot.editor.app import STATIC_DIR, build_editor_app

SOURCE = '# keep me\ndescription: d\ntext:\n- model: m   # and me\n'


@pytest.fixture
def root(tmp_path):
    (tmp_path / 'a.pdl').write_text(SOURCE)
    (tmp_path / 'broken.pdl').write_text('text: [')
    return tmp_path


def call(root, method, url, base_url='http://127.0.0.1:8710', **kwargs):
    async def send():
        transport = httpx.ASGITransport(app=build_editor_app(root, make_dispatcher()))
        async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
            return await client.request(method, url, **kwargs)

    return asyncio.run(send())


def open_file(root, name='a.pdl'):
    response = call(root, 'GET', f'/api/files/{name}')
    assert response.status_code == 200, response.text
    return response.json()


def test_page_assets_and_catalogue(root):
    page = call(root, 'GET', '/')
    assert page.status_code == 200
    assert "default-src 'self'" in page.headers['content-security-policy']
    for asset in ('blocks.js', 'editor.js', 'editor.css', 'vendor/blockly/blockly_compressed.js', 'vendor/blockly/msg/en.js',
                  'vendor/blockly/field-multilineinput.js'):
        assert asset in page.text
        assert call(root, 'GET', f'/static/{asset}').status_code == 200
    assert (STATIC_DIR / 'vendor' / 'blockly' / 'LICENSE').is_file()
    assert call(root, 'GET', '/api/blocks').json()['programType'] == 'pdl_program'
    assert call(root, 'GET', '/api/files').json()['files'] == ['a.pdl', 'broken.pdl']


def test_saving_an_unchanged_program_leaves_the_file_alone(root):
    opened = open_file(root)
    assert opened['comments'] is True
    saved = call(root, 'PUT', '/api/files/a.pdl',
                 json={'workspace': opened['workspace'], 'version': opened['version']}).json()
    assert saved['written'] is False
    assert (root / 'a.pdl').read_text() == SOURCE


def test_an_edit_is_saved_and_reopens(root):
    opened = open_file(root)
    opened['workspace']['blocks']['blocks'][0]['fields']['description'] = 'edited'
    saved = call(root, 'PUT', '/api/files/a.pdl',
                 json={'workspace': opened['workspace'], 'version': opened['version']}).json()
    assert saved['written'] is True
    assert (root / 'a.pdl').read_text() == 'description: edited\ntext:\n- model: m\n'
    assert open_file(root)['version'] == saved['version']
    stale = call(root, 'PUT', '/api/files/a.pdl',
                 json={'workspace': opened['workspace'], 'version': opened['version']})
    assert stale.status_code == 409


def test_a_new_program_can_be_created(root):
    made = call(root, 'POST', '/api/to-blocks', json={'text': 'text:\n- repeat: a\n'}).json()
    assert [issue['path'] for issue in made['issues']] == ['text[0]']
    converted = call(root, 'POST', '/api/to-yaml', json={'workspace': made['workspace']}).json()
    assert converted['text'] == 'text:\n- repeat: a\n'
    saved = call(root, 'PUT', '/api/files/new.pdl', json={'workspace': made['workspace'], 'version': None})
    assert saved.status_code == 200  # a program with problems can still be saved
    assert (root / 'new.pdl').exists()


@pytest.mark.parametrize(
    ('method', 'url', 'kwargs', 'status'),
    [
        ('GET', '/api/files/missing.pdl', {}, 404),
        ('GET', '/api/files/broken.pdl', {}, 422),
        ('GET', '/api/files/%2E%2E/%2E%2E/etc/passwd.pdl', {}, 400),
        ('GET', '/api/files//etc/passwd.pdl', {}, 400),
        ('PUT', '/api/files/a.pdl', {'json': {'workspace': {}, 'version': None}}, 422),
        ('PUT', '/api/files/a.pdl', {'json': {'workspace': {}, 'version': 3}}, 400),
        ('POST', '/api/to-yaml', {'content': '{}', 'headers': {'content-type': 'text/plain'}}, 415),
        ('POST', '/api/to-yaml', {'content': '{', 'headers': {'content-type': 'application/json'}}, 400),
        ('POST', '/api/to-yaml', {'json': [1]}, 400),
        ('POST', '/api/to-blocks', {'json': {'text': 5}}, 400),
        ('POST', '/api/to-blocks', {'json': {'text': 'x' * (editor_app.MAX_BODY_BYTES + 1)}}, 413),
        ('POST', '/api/to-blocks', {'json': {'text': 'a: &a [*a]'}}, 422),
    ],
)
def test_refusals_are_problem_documents(root, method, url, kwargs, status):
    response = call(root, method, url, **kwargs)
    assert response.status_code == status, response.text
    assert response.headers['content-type'] == 'application/problem+json'
    assert str(root) not in response.text
    assert (root / 'a.pdl').read_text() == SOURCE


def test_alias_expansion_is_refused(root):
    bomb = 'a: &a [x, x, x, x, x, x, x, x, x, x]\n'
    for previous, name in zip('abcdefg', 'bcdefgh', strict=False):
        bomb += f'{name}: &{name} [{", ".join([f"*{previous}"] * 10)}]\n'
    assert call(root, 'POST', '/api/to-blocks', json={'text': bomb}).status_code == 422


@pytest.mark.parametrize('base_url', ['http://evil.example', 'http://127.0.0.1.evil.example:8710'])
def test_foreign_host_headers_are_refused(root, base_url):
    assert call(root, 'GET', '/api/files', base_url=base_url).status_code == 403


@pytest.mark.parametrize('base_url', ['http://localhost:8710', 'http://[::1]:8710'])
def test_local_host_headers_are_accepted(root, base_url):
    assert call(root, 'GET', '/api/files', base_url=base_url).status_code == 200


def test_internal_errors_reveal_nothing(root, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError('secret detail')

    monkeypatch.setattr(editor_app, 'yaml_to_workspace', explode)
    response = call(root, 'GET', '/api/files/a.pdl')
    assert response.status_code == 500
    assert 'secret' not in response.text
    assert response.json()['instance'].startswith('urn:uuid:')


def test_unknown_paths_are_problem_documents(root):
    response = call(root, 'GET', '/api/nothing-here')
    assert response.status_code == 404
    assert response.headers['content-type'] == 'application/problem+json'
