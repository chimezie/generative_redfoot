'''Validation uses the interpreter's parser and points at the block that is wrong.'''

import pytest

from generative_redfoot.cli import make_dispatcher
from generative_redfoot.editor.validate import check
from tests.editor_helpers import program_of
from tests.test_editor_convert import SOURCES, critique_dispatcher


def issues(source):
    return check(program_of(source), make_dispatcher())


def test_a_good_program_has_no_issues():
    assert issues('cache: "*"\ntext:\n- model: m\n  defs: {a: 1, b: {text: x}, c: {not: a block}}\n') == []


@pytest.mark.parametrize(
    ('source', 'path', 'fragment'),
    [
        ('text:\n- a\n- model: m\n  modle: x\n', 'text[1]', 'modle'),
        ('text:\n- repeat: a\n', 'text[0]', 'at least one of'),
        ('text:\n- text:\n  - repeat: a\n', 'text[0].text[0]', 'at least one of'),
        ('text:\n- read_from_wordloom: a.loom.toml\n', 'text[0]', "'items'"),
        ('text:\n- model: m\n  input: {repeat: a}\n', 'text[0].input', 'at least one of'),
        ('text:\n- model: m\n  defs: {x: {text: a, typo: 1}}\n', 'text[0].defs.x', 'typo'),
        ('surprise: 1\ntext: [a]\n', '', 'surprise'),
        ('description: nothing to run\n', '', "'text'"),
        ('cache: [{text: [a]}]\ntext: [a]\n', 'cache', 'content_model'),
        ('cache: [{text: [{content_model: m, name: n}]}]\ntext: [a]\n', 'cache[0].text[0]', "'file'"),
        ('server: {host: h, port: 1, path: /p}\ntext: [a]\n', 'server.request_body_marker', 'request_body_marker'),
        ('server: {host: h, port: x, path: /p, request_body_marker: m}\ntext: [a]\n', 'server.port', 'number'),
        (
            'server: {host: h, port: 1, path: /p, request_body_marker: m, max_tokens: 0}\ntext: [a]\n',
            'server.max_tokens',
            'positive whole number',
        ),
    ],
)
def test_mistakes_are_reported_where_they_are(source, path, fragment):
    found = issues(source)
    assert [issue.path for issue in found] == [path], found
    assert fragment in found[0].message
    assert found[0].block_id


def test_every_broken_block_is_reported():
    assert [issue.path for issue in issues('text:\n- repeat: a\n- nobody: claims\n')] == ['text[0]', 'text[1]']


def test_content_model_outside_the_cache_is_a_warning():
    found = issues('text:\n- content_model: m\n  name: n\n  file: f\n')
    assert [(issue.path, issue.severity) for issue in found] == [('text[0]', 'warning')]


def test_validation_does_not_open_files():
    assert issues('text:\n- read: /no/such/file\n- PDF_filename_txt: /no/such.pdf\n'
                  '- read_from_wordloom: missing.loom.toml\n  items: x\n') == []


def test_a_block_of_an_extension_that_is_not_loaded_says_so():
    found = issues(SOURCES['examples/custom_block/critique.pdl'])
    assert [issue.path for issue in found] == ['text[2]']
    assert found[0].message == (
        'no loaded block type claims `critique_model`; start the editor with --extension to edit this block'
    )


def test_a_loaded_extension_block_is_checked_by_its_class():
    dispatcher = critique_dispatcher()
    source = 'text:\n- critique_model: m\n  revisons: 2\n'
    found = check(program_of(source, dispatcher), dispatcher)
    assert [issue.path for issue in found] == ['text[0]']
    assert "did you mean 'revisions'" in found[0].message
