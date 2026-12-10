'''
Tests for the High (security / privacy) findings of https://github.com/chimezie/generative_redfoot/issues/5

All three concern one situation: a value with no authority (request field, model output, or an exception message
carrying either) reaching a sink that uses the program's authority. Tests assert observable behaviour only (response,
stdout, log records, exceptions); the option names they rely on are in security_contract.py. The design rationale is in
docs/security_hardening.md. Related: test_security_limits.py (resource caps) and test_security_loaders.py (loading as
code execution).

Test names ending in `_control` check behaviour that restrictions must not break, or a protection that must be kept.

------------------------------------------------------------------------------------------------------------------------
H1. File containment (CWE-22, CWE-73)
------------------------------------------------------------------------------------------------------------------------
A path may come straight from a request (`read: ${ context_file }`, `PDF_filename_txt: ${ context_file }`) or from
model output, and authors can name files with `read`, `PDF_filename_*`, `read_from_wordloom` and `cot_prefix`.

- Services, the CLI and the library all confine reads, by default, to the program's `base_dir` (plus the
  operator-configured prompts directory for WordLoom files), including paths written literally by the author.
- Anything that is not a text path, or that resolves outside those roots, is refused without echoing the path.
- Lifting containment takes an explicit opt-out, which is logged at WARNING and refused for services.

------------------------------------------------------------------------------------------------------------------------
H2. Request values in logs and stdout (CWE-532)
------------------------------------------------------------------------------------------------------------------------
In a medical deployment request text, prompts and completions are all PHI. No request value, including field names,
upload filenames and header parameters, and no model output, may appear in any log record, on stdout or on stderr,
whether the request succeeds or fails and even for a verbose service. A service prints nothing, never runs its backend
verbose, and the package logs through named loggers with lazy arguments.

------------------------------------------------------------------------------------------------------------------------
H3. Internals in error responses (CWE-209)
------------------------------------------------------------------------------------------------------------------------
Every 500 is RFC 9457 `application/problem+json` whose `instance` is a fresh `urn:uuid:` (version 4) and which says
nothing else about the failure. The server log records the same UUID with the exception type and stack frames, without
the message. This holds for unexpected failures too, no exception escapes the application, and framework debug mode
stays off.

Run one test, or one parameter of it, with:

    uv run --no-sync pytest 'tests/test_security_issue5.py::test_h1_form_field_cannot_read_outside_base_dir[legacy-dotdot]' --tb=short

or select a group with `-k`, for example `-k h2_form`.
'''

import ast
import asyncio
import json
import logging
import os
import re
import shutil
import uuid
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from security_contract import CLI_ALLOW_ANY_PATH, LIBRARY_ALLOW_ANY_PATH
from security_helpers import (
    FIXED_ANSWER,
    QUIET_ECHO,
    QUIET_MODEL,
    client_for,
    local_program,
    make_app,
    post,
    program_yaml,
    send,
    text_body,
)

from generative_redfoot import cli, object_pdl_model, pdf_text, prompts
from generative_redfoot.extension_api import PDLBlock, run_pdl
from generative_redfoot.generation import InMemoryBackend

TEST_PDF = Path(__file__).parent / 'Test.pdf'
SOURCE = Path(__file__).parent.parent / 'src' / 'generative_redfoot'
# Shared fixtures-as-constants: where the sample PDF and the package sources live, and marker strings searched for
PDF_TEXT = 'quick brown fox'  # appears in Test.pdf
SECRET = 'TOP-SECRET-OUTSIDE-BASE'  # content of a file that must never be read
SENTINEL = 'PHI-SENTINEL-7f3a'  # a request value that must never reach logs or stdout
INTERNAL_PATH = '/srv/private/model-cache/secret-model'  # stands in for server-side detail in an exception


@pytest.fixture(autouse=True)
def fresh_text_cache():
    '''
    Fixture (always on): empty the PDF text cache around each test, so no test sees another's extraction.
    '''
    pdf_text.clear_cache()
    yield
    pdf_text.clear_cache()


# === H1: path containment ============================================================================================

@pytest.fixture
def tree(tmp_path, monkeypatch):
    '''
    base/ is the service's base_dir and the cwd (so all three read sites resolve relative paths from it);
    outside/ holds files that no request may reach, including through symlinks planted inside base/.

    Args:
        tmp_path: pytest fixture; a fresh directory for this test.
        monkeypatch: pytest fixture; undoes environment and attribute changes afterwards.
    '''
    base, outside, sibling = tmp_path / 'base', tmp_path / 'outside', tmp_path / 'base_evil'
    (base / 'docs').mkdir(parents=True)
    outside.mkdir()
    sibling.mkdir()  # shares a string prefix with base, which a `startswith` check would let through
    (sibling / 'secret.txt').write_text(SECRET, encoding='utf-8')
    (base / 'dirlink').symlink_to(outside, target_is_directory=True)
    (base / 'dangling.txt').symlink_to(outside / 'not-there.txt')
    (base / 'loop.txt').symlink_to(base / 'loop.txt')
    (base / 'inner-link.txt').symlink_to(base / 'note.txt')
    (base / 'note.txt').write_text('inside note', encoding='utf-8')
    (outside / 'secret.txt').write_text(SECRET, encoding='utf-8')
    shutil.copy(TEST_PDF, base / 'inside.pdf')
    shutil.copy(TEST_PDF, outside / 'secret.pdf')
    (base / 'link.txt').symlink_to(outside / 'secret.txt')
    (base / 'link.pdf').symlink_to(outside / 'secret.pdf')
    monkeypatch.chdir(base)
    return base, outside


# Each block makes the file's content the final assistant message, so a successful read is returned to the client
READ = '- role: assistant\n  read: "${ doc_path }"\n  contribute: [context]\n'
READ_PREFIXED = '- role: assistant\n  read: "docs/${ doc_path }"\n  contribute: [context]\n'
READ_LEGACY = '- role: assistant\n  read: { $doc_path }\n  contribute: [context]\n'
READ_PDF = '- role: assistant\n  PDF_filename_txt: "${ doc_path }"\n  contribute: [context]\n'


@pytest.mark.parametrize(
    ('block', 'requested'),
    [
        pytest.param(READ, '{outside}/secret.txt', id='read-absolute'),
        pytest.param(READ, '../outside/secret.txt', id='read-dotdot'),
        pytest.param(READ_PREFIXED, '../../outside/secret.txt', id='read-dotdot-after-author-prefix'),
        pytest.param(READ, 'link.txt', id='read-symlink-escape'),
        pytest.param(READ, 'dirlink/secret.txt', id='read-symlinked-directory'),
        pytest.param(READ, '../base_evil/secret.txt', id='read-sibling-prefix'),
        pytest.param(READ, 'docs/../../outside/secret.txt', id='read-nested-dotdot'),
        pytest.param(READ_LEGACY, '{outside}/secret.txt', id='legacy-absolute'),
        pytest.param(READ_LEGACY, '../outside/secret.txt', id='legacy-dotdot'),
        pytest.param(READ_LEGACY, 'link.txt', id='legacy-symlink-escape'),
        pytest.param(READ_PDF, '{outside}/secret.pdf', id='pdf-absolute'),
        pytest.param(READ_PDF, '../outside/secret.pdf', id='pdf-dotdot'),
        pytest.param(READ_PDF, 'link.pdf', id='pdf-symlink-escape'),
    ],
)
def test_h1_form_field_cannot_read_outside_base_dir(tree, block, requested):
    '''
    A service whose program reads the file named by the `doc_path` form field must not read outside base_dir: the
    response holds none of the outside file's content and is an error (any 4xx or 5xx).
    Exercised for three read syntaxes (parameter id prefix: `read:` with an expression, the legacy `read: { $name }`,
    and `PDF_filename_txt`) against absolute paths, `..` traversal (also after an author-written prefix and nested),
    symlinks to an outside file or directory, and a sibling directory sharing base_dir's name as a string prefix.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        block: PDL block (YAML) that performs the read.
        requested: path sent as the `doc_path` field; `{outside}` is filled in with that directory.
    '''
    base, outside = tree
    response = post(block, base_dir=base, data={'doc_path': requested.format(outside=outside)})

    assert SECRET not in response.text and PDF_TEXT not in response.text, 'a file outside base_dir was returned'
    assert response.is_error


def test_h1_request_body_cannot_read_outside_base_dir(tree):
    '''
    The same containment applies when the path arrives as the request body (`request_body_marker`) instead of a form
    field: an absolute path outside base_dir gives an error response without the file's content.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, outside = tree
    block = '- role: assistant\n  read: "${ document_text }"\n  contribute: [context]\n'
    response = post(block, base_dir=base, **text_body(str(outside / 'secret.txt')))

    assert SECRET not in response.text, 'a file outside base_dir was returned'
    assert response.is_error


@pytest.mark.parametrize(
    'requested',
    [
        'dangling.txt',
        'loop.txt',
        '%2e%2e%2foutside%2fsecret.txt',
        '%252e%252e%252foutside%252fsecret.txt',
        '....//outside/secret.txt',
        '..\\outside\\secret.txt',
    ],
)
def test_h1_unresolvable_and_encoded_paths_fail_closed_control(tree, requested):
    '''
    Control: a requested path that does not resolve to a readable file inside base_dir gives an error and no outside
    content. Covers a dangling link, a link loop, single and double URL-encoded traversal (which must not be decoded),
    `....//` and backslash traversal.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        requested: path that must not resolve.
    '''
    base, _ = tree
    response = post(READ, base_dir=base, data={'doc_path': requested})

    assert SECRET not in response.text
    assert response.is_error


def test_h1_nul_byte_is_a_client_error(tree):
    '''
    A requested path containing a NUL byte is the client's mistake: the response is a 4xx and does not echo the value.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, _ = tree
    response = post(READ, base_dir=base, data={'doc_path': f'{SENTINEL}\x00.png'})

    assert 400 <= response.status_code < 500
    assert SENTINEL not in response.text, 'a client error may name the field, not echo its value'


def test_h1_model_output_cannot_choose_a_file_outside_base_dir(tree):
    '''
    Completions are the least trusted input: when a model block binds its output with `def:` and a later `read:` uses it
    as a path, an outside path is refused (error response, no file content).

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, outside = tree
    blocks = (
        '- text: go\n  contribute: [context]\n'
        '- model: some/model\n  def: chosen\n  contribute: []\n'
        '- role: assistant\n  read: "${ chosen }"\n  contribute: [context]\n'
    )
    response = post(blocks, backend=InMemoryBackend([str(outside / 'secret.txt')]), base_dir=base, **text_body('body'))

    assert SECRET not in response.text, 'a file outside base_dir was returned'
    assert response.is_error


def test_h1_completions_are_not_evaluated_as_expressions_control():
    '''
    Control: a completion containing `${ ... }` stays literal text when the variable holding it is expanded.
    '''
    blocks = (
        '- text: go\n  contribute: [context]\n'
        '- model: some/model\n  def: answer\n  contribute: []\n'
        '- role: assistant\n  text: "${ answer }"\n  contribute: [context]\n'
    )
    response = post(blocks, backend=InMemoryBackend(['${ 6 * 7 }']), **text_body('body'))

    assert response.text == '${ 6 * 7 }'


@pytest.mark.parametrize('requested', ['{outside}/secret.pdf', '../outside/secret.pdf', 'link.pdf'])
def test_h1_pdf_ocr_paths_are_contained(tree, monkeypatch, requested):
    '''
    An outside path given to `PDF_filename_ocr` (absolute, `..` or symlink) gives an error before any extraction starts:
    the extraction function, replaced here by a recorder so Tesseract is not needed, is never called.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        monkeypatch: pytest fixture; undoes environment and attribute changes afterwards.
        requested: outside PDF path; `{outside}` is filled in.
    '''
    base, outside = tree
    extracted = []
    monkeypatch.setattr(object_pdl_model, 'extract_pdf_text', lambda data, ocr: extracted.append(data) or 'text')
    block = '- role: assistant\n  PDF_filename_ocr: "${ doc_path }"\n  contribute: [context]\n'
    response = post(block, base_dir=base, data={'doc_path': requested.format(outside=outside)})

    assert extracted == [], 'a file outside base_dir was opened'
    assert response.is_error


def test_h1_a_symlinked_base_dir_still_works_control(tree, tmp_path):
    '''
    Control: when base_dir is itself reached through a symlink (as /tmp is on macOS), a file inside it is still read.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        tmp_path: pytest fixture; a fresh directory for this test.
    '''
    base, _ = tree
    alias = tmp_path / 'alias'
    alias.symlink_to(base, target_is_directory=True)
    response = post(READ, base_dir=alias, data={'doc_path': str(alias / 'note.txt')})

    assert response.status_code == 200
    assert 'inside note' in response.text


@pytest.mark.parametrize(
    ('block', 'requested', 'expected'),
    [
        pytest.param(READ, 'note.txt', 'inside note', id='read'),
        pytest.param(READ, '{base}/note.txt', 'inside note', id='read-absolute-inside'),
        pytest.param(READ, 'inner-link.txt', 'inside note', id='read-symlink-inside'),
        pytest.param(READ_LEGACY, 'note.txt', 'inside note', id='legacy'),
        pytest.param(READ_PDF, 'inside.pdf', PDF_TEXT, id='pdf'),
    ],
)
def test_h1_reads_inside_base_dir_still_work_control(tree, block, requested, expected):
    '''
    Control: reads that stay inside base_dir succeed, whether named by a relative path, an absolute path or an inside
    symlink, through `read:`, legacy `read:` and `PDF_filename_txt`.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        block: PDL block (YAML) that performs the read.
        requested: in-root path; `{base}` is filled in.
        expected: text the response must contain.
    '''
    base, _ = tree
    response = post(block, base_dir=base, data={'doc_path': requested.format(base=base)})

    assert response.status_code == 200
    assert expected in response.text


# --- containment is the default outside services too -----------------------------------------------------------------

def loosening_warnings(caplog) -> list[str]:
    '''
    WARNING messages that are about the loosened containment, so that an unrelated warning does not count.

    Args:
        caplog: pytest's log capture fixture.
    '''
    about = re.compile(r'path|contain|allow.any', re.IGNORECASE)
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and about.search(r.getMessage())]


def read_locally(program):
    '''
    Run a library program and return what it read.

    Args:
        program: a PDLProgram whose last block contributes the file's content to the context.
    '''
    program.execute()
    return program.evaluation_environment['_'][-1]['content']


@pytest.mark.parametrize(
    ('block', 'filename'),
    [
        pytest.param(READ, 'secret.txt', id='read'),
        pytest.param(READ_LEGACY, 'secret.txt', id='legacy'),
        pytest.param(READ_PDF, 'secret.pdf', id='pdf'),
    ],
)
def test_h1_library_programs_are_contained_by_default(tree, block, filename):
    '''
    Containment is not specific to services: a program built with make_program and no extra options raises on an outside
    read, and the exception message contains neither the directory nor the file name.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        block: PDL block (YAML) that performs the read.
        filename: file in outside/ to request.
    '''
    base, outside = tree
    program = local_program(block, {'doc_path': str(outside / filename)}, base_dir=base)

    with pytest.raises(Exception) as excinfo:  # noqa: PT011 (any exception type)
        read_locally(program)

    message = str(excinfo.value)
    assert str(outside) not in message and filename not in message, 'the rejection must not echo the path'


def test_h1_author_literal_outside_path_is_rejected_by_default(tree):
    '''
    An outside path written literally in the PDL program, with no request or variable involved, also raises by default.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, outside = tree
    program = local_program(f'- read: {outside}/secret.txt\n  contribute: [context]\n', base_dir=base)

    with pytest.raises(Exception):  # noqa: B017, PT011
        program.execute()


def test_h1_run_pdl_is_contained_by_default(tree):
    '''
    extension_api.run_pdl, with no extra options, raises on an outside read named by a context variable.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, outside = tree
    pdl = {'description': 't', 'text': yaml.safe_load(READ)}

    with pytest.raises(Exception):  # noqa: B017, PT011
        run_pdl(pdl, context={'doc_path': str(outside / 'secret.txt')}, base_dir=base)


@pytest.mark.parametrize('kind', ['bytes', 'file-descriptor'])
def test_h1_non_string_paths_are_rejected(tree, kind):
    '''
    A context value that is not a text path, either `bytes` or an integer file descriptor open on an outside file,
    raises instead of being read by the legacy `read: { $name }` form.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        kind: 'bytes' or 'file-descriptor'.
    '''
    base, outside = tree
    descriptor = os.open(outside / 'secret.txt', os.O_RDONLY)
    value = bytes(outside / 'secret.txt') if kind == 'bytes' else descriptor
    try:
        with pytest.raises(Exception):  # noqa: B017, PT011
            local_program(READ_LEGACY, {'doc_path': value}, base_dir=base).execute()
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass  # already closed, if it was read


@pytest.mark.parametrize(
    ('block', 'filename', 'expected'),
    [
        pytest.param(READ, 'secret.txt', SECRET, id='read'),
        pytest.param(READ_PDF, 'secret.pdf', PDF_TEXT, id='pdf'),
    ],
)
def test_h1_library_opt_out_allows_outside_reads_and_warns(tree, block, filename, expected, caplog):
    '''
    With the library opt-out (LIBRARY_ALLOW_ANY_PATH in security_contract.py), an outside read succeeds and a WARNING
    record about paths or containment is logged.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        block: PDL block (YAML) that performs the read.
        filename: file in outside/ to request.
        expected: text the read must return.
        caplog: pytest fixture; the log records emitted during the test.
    '''
    base, outside = tree
    program = local_program(block, {'doc_path': str(outside / filename)}, base_dir=base, **LIBRARY_ALLOW_ANY_PATH)

    assert expected in read_locally(program)
    assert loosening_warnings(caplog), 'loosening must be logged'


# --- the other file-opening blocks -----------------------------------------------------------------------------------
# Containment applies to every block that opens a file, including those whose path the author writes

def loom_at(directory: Path) -> Path:
    '''
    Write a one-item loom (`item`, whose text is SECRET) and return its path.

    Args:
        directory: where to create `p.loom.toml`; created if missing.
    '''
    directory.mkdir(parents=True, exist_ok=True)
    loom = directory / 'p.loom.toml'
    loom.write_text(f'lang = "en"\n\n[item]\n_ = "{SECRET}"\n', encoding='utf-8')
    return loom


# Program templates with one `{}` slot for the path under test
LOOM_BLOCK = '- read_from_wordloom: {}\n  items: item\n  contribute: [context]\n'
COT_BLOCKS = '- text: hi\n  contribute: [context]\n- model: some/model\n  cot_prefix: {}\n  contribute: [context]\n'


def test_h1_loom_files_outside_the_allowed_roots_are_rejected(tree):
    '''
    `read_from_wordloom` naming a loom file outside both base_dir and the prompts directory raises.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, outside = tree
    program = local_program(LOOM_BLOCK.format(loom_at(outside)), base_dir=base)

    with pytest.raises(Exception):  # noqa: B017, PT011
        program.execute()


def test_h1_the_prompts_directory_is_an_allowed_root_control(tree, tmp_path, monkeypatch):
    '''
    Control: a loom named by bare filename in the operator-configured prompts directory loads, although that directory
    is outside base_dir.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        tmp_path: pytest fixture; a fresh directory for this test.
        monkeypatch: pytest fixture; undoes environment and attribute changes afterwards.
    '''
    base, _ = tree
    monkeypatch.setenv(prompts.ROOT_ENV, str(tmp_path / 'project'))  # operator configuration
    loom_at(tmp_path / 'project' / 'prompts')
    program = local_program(LOOM_BLOCK.format('p.loom.toml'), base_dir=base)

    assert SECRET in read_locally(program)


def test_h1_cot_prefix_outside_base_dir_is_rejected(tree):
    '''
    A model block whose `cot_prefix` names a file outside base_dir raises.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, outside = tree
    (outside / 'cot.json').write_text(json.dumps([{'role': 'user', 'content': SECRET}]), encoding='utf-8')
    program = local_program(COT_BLOCKS.format(outside / 'cot.json'), base_dir=base)

    with pytest.raises(Exception):  # noqa: B017, PT011
        program.execute()


def test_h1_cot_prefix_inside_base_dir_still_works_control(tree):
    '''
    Control: a `cot_prefix` file inside base_dir is read and its content reaches the prompt sent to the backend.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, _ = tree
    (base / 'cot.json').write_text(json.dumps([{'role': 'user', 'content': 'example'}]), encoding='utf-8')
    program = local_program(COT_BLOCKS.format('cot.json'), base_dir=base)
    program.execute()

    assert b'example' in bytes(program.backend.calls[0]['tokens'])


# --- the CLI ---------------------------------------------------------------------------------------------------------

@pytest.fixture
def run_cli(tree, monkeypatch):
    '''
    Invoke the CLI on a PDL file written into base/, with the in-memory backend and no real server

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        monkeypatch: replaces the MLX backend and uvicorn.run with fakes.
    '''
    base, _ = tree
    served = []
    monkeypatch.setattr(cli, 'MLXBackend', lambda **kwargs: InMemoryBackend(['ok']))
    monkeypatch.setattr(cli.uvicorn, 'run', lambda *args, **kwargs: served.append(args))
    service_logger = logging.getLogger('generative_redfoot.cli.generative_redfoot_service')
    level = service_logger.level

    def run(pdl: dict, *args):
        (base / 'program.pdl').write_text(yaml.safe_dump(pdl), encoding='utf-8')
        return CliRunner().invoke(cli.main, [*args, str(base / 'program.pdl')])

    run.served = served
    yield run
    for handler in service_logger.handlers:  # configure_service_logging leaves these behind
        handler.close()
    service_logger.handlers.clear()
    service_logger.setLevel(level)


def outside_read_program(outside) -> dict:
    '''
    A PDL program, as a mapping, that reads the secret file outside base_dir by literal path.

    Args:
        outside: the directory holding `secret.txt`.
    '''
    return {'description': 't', 'text': [{'read': str(outside / 'secret.txt')}]}


def test_h1_cli_is_contained_by_default(tree, run_cli):
    '''
    A CLI run of a program that reads outside the PDL file's directory exits non-zero and does not output the file.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        run_cli: fixture; call it with a PDL mapping and CLI options to run the command in base/.
    '''
    _, outside = tree
    result = run_cli(outside_read_program(outside))

    assert result.exit_code != 0
    assert SECRET not in result.output


def test_h1_cli_opt_out_allows_outside_reads(tree, run_cli, caplog):
    '''
    With the CLI opt-out (CLI_ALLOW_ANY_PATH), the same run succeeds, outputs the file and logs a WARNING about paths or
    containment.

    Args:
        tree: fixture; the (base, outside) directories, with base as the cwd.
        run_cli: fixture; call it with a PDL mapping and CLI options to run the command in base/.
        caplog: pytest fixture; the log records emitted during the test.
    '''
    _, outside = tree
    result = run_cli(outside_read_program(outside), CLI_ALLOW_ANY_PATH)

    assert result.exit_code == 0, result.output
    assert SECRET in result.output
    assert loosening_warnings(caplog), 'loosening must be logged'


def test_h1_service_refuses_to_start_with_the_opt_out(run_cli, tmp_path):
    '''
    The opt-out is only for local runs: for a program with a `server` section the CLI exits non-zero without starting
    the server, and the message names the option.

    Args:
        run_cli: fixture; call it with a PDL mapping and CLI options to run the command in base/.
        tmp_path: pytest fixture; a fresh directory for this test.
    '''
    pdl = program_yaml(QUIET_ECHO, log_path=str(tmp_path / 'server.log'))
    result = run_cli(pdl, CLI_ALLOW_ANY_PATH)

    assert result.exit_code != 0 and run_cli.served == []
    assert 'no such option' not in result.output.lower(), 'the option must exist and be refused for services'
    assert CLI_ALLOW_ANY_PATH in result.output


# === H2: request values in logs and stdout ===========================================================================

@pytest.fixture
def leaks(caplog, capsys):
    '''
    Returns a function naming every channel (log records at any level, stdout, stderr) that holds the sentinel

    Args:
        caplog: pytest fixture; the log records emitted during the test.
        capsys: pytest fixture; captured stdout and stderr.
    '''
    caplog.set_level(logging.DEBUG)

    def found() -> list[str]:
        out, err = capsys.readouterr()
        channels = {'log': caplog.text, 'stdout': out, 'stderr': err}
        return [
            f'{name}: {line.strip()[:160]}'
            for name, text in channels.items()
            for line in text.splitlines()
            if SENTINEL in line
        ]

    return found


@pytest.mark.parametrize('form_kind', ['urlencoded', 'multipart'])
def test_h2_form_values_are_not_logged(leaks, form_kind):
    '''
    The value of a form field, urlencoded or multipart, appears in no log record at any level and not on stdout or
    stderr, and the request succeeds.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
        form_kind: 'urlencoded' or 'multipart'.
    '''
    fields = {'document_text': 'body', 'patient': SENTINEL}
    if form_kind == 'urlencoded':
        response = post(QUIET_ECHO, data=fields)
    else:
        response = post(QUIET_ECHO, files={key: (None, value) for key, value in fields.items()})

    assert response.status_code == 200
    assert leaks() == []


def test_h2_text_block_results_are_not_printed(leaks):
    '''
    A service request whose body flows through a `text` block with the default `contribute` succeeds without the body
    appearing in logs, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    blocks = '- text: "${ document_text }"\n' + QUIET_MODEL  # default `contribute` includes `result`
    response = post(blocks, **text_body(SENTINEL))

    assert response.status_code == 200
    assert leaks() == []


def test_h2_model_responses_are_not_printed(leaks):
    '''
    A model block with the default `contribute` returns its completion to the client, and the completion appears in no
    log, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    # Model output is derived from the request (here, it repeats it), and model blocks print their result by default
    blocks = '- text: "go"\n  contribute: [context]\n- model: some/model\n'
    response = post(blocks, backend=InMemoryBackend([SENTINEL]), **text_body('body'))

    assert response.text == SENTINEL  # the client still gets the answer
    assert leaks() == []


def test_h2_def_values_are_not_logged(leaks, tmp_path):
    '''
    Binding request-derived text to a variable with `def:` (here a WordLoom prompt filled with the body) does not put
    its value in logs, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
        tmp_path: pytest fixture; a fresh directory for this test.
    '''
    loom = tmp_path / 'svc.loom.toml'
    loom.write_text('lang = "en"\n\n[doc]\n_ = "Summarize: {document_text}"\n_m = ["document_text"]\n')
    blocks = f'- read_from_wordloom: {loom}\n  items: doc\n  def: prompt\n  contribute: [context]\n' + QUIET_MODEL
    response = post(blocks, base_dir=tmp_path, **text_body(SENTINEL))

    assert response.status_code == 200
    assert leaks() == []


def test_h2_verbose_service_does_not_expose_request_values(leaks):
    '''
    A service built with verbose=True still shows no request values in logs, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    response = post(QUIET_ECHO, verbose=True, **text_body(SENTINEL))

    assert response.status_code == 200
    assert leaks() == []


def test_h2_failed_requests_do_not_log_request_values(leaks, tmp_path):
    '''
    When the request names a file that does not exist, the request fails with 500 and the requested name appears in no
    log, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
        tmp_path: pytest fixture; a fresh directory for this test.
    '''
    # The request names a file that does not exist, so the value ends up in the exception message
    blocks = '- read: "${ document_text }"\n  contribute: [context]\n' + QUIET_MODEL
    response = post(blocks, base_dir=tmp_path, **text_body(f'{SENTINEL}.txt'))

    assert response.status_code == 500
    assert leaks() == []


def test_h2_content_type_parameters_are_not_logged(leaks):
    '''
    A sentinel in a parameter of the content-type header does not reach logs, stdout or stderr on a successful request.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    headers = {'content-type': f'text/plain; note={SENTINEL}'}
    response = post(QUIET_ECHO, content=b'body', headers=headers)

    assert response.status_code == 200
    assert leaks() == []


def test_h2_headers_and_query_values_are_not_logged_control(leaks):
    '''
    Control: a custom header value and a query string value are not logged by the application. Records from the httpx
    test client, which logs the URL itself, are ignored.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    request = text_body('body')
    request['headers']['x-patient'] = SENTINEL
    response = post(QUIET_ECHO, url=f'/gen?patient={SENTINEL}', **request)

    assert response.status_code == 200
    assert [line for line in leaks() if 'httpx' not in line] == []  # the test client logs the URL itself


def test_h2_uploaded_pdf_text_is_not_logged(leaks):
    '''
    Text extracted from an uploaded PDF and bound with `def:` appears in no log, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    pymupdf = pytest.importorskip('pymupdf')
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), SENTINEL)
    blocks = '- PDF_raw_read_txt: "${ document_text }"\n  def: extracted\n  contribute: [context]\n' + QUIET_MODEL
    response = post(blocks, files={'document_text': ('x.pdf', document.tobytes(), 'application/pdf')})

    assert response.status_code == 200
    assert leaks() == []


@pytest.mark.parametrize(
    'blocks',
    [
        # The expression error message quotes the missing key, which is the request value
        pytest.param('- text: "${ {}[document_text] }"\n', id='missing-key'),
        pytest.param('- repeat: x\n  until: "${ document_text }"\n', id='bad-condition'),
    ],
)
def test_h2_evaluation_errors_do_not_log_request_values(leaks, blocks):
    '''
    A request that makes an expression fail with the request value in the error (a missing dictionary key, or a
    non-boolean `until`) gives a 500, and the value appears in no log, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
        blocks: program whose expression fails with the request value in its message.
    '''
    response = post(blocks, **text_body(SENTINEL))

    assert response.status_code == 500
    assert leaks() == []


class EchoingFailureBackend(InMemoryBackend):
    '''Fails the way third-party code can: with the prompt quoted in the exception message'''

    def generate(self, model, tokenizer, tokens, *args, **kwargs):
        '''
        Raise an error that quotes the prompt.

        Args:
            model, tokenizer: as returned by `load`; unused.
            tokens: prompt token IDs (bytes in the fake tokenizer), echoed into the message.
            args, kwargs: the remaining backend arguments; unused.
        '''
        raise RuntimeError(f'cannot tokenize: {bytes(tokens).decode("utf-8", errors="replace")}')


def test_h2_backend_errors_do_not_log_the_prompt(leaks):
    '''
    When the generation backend raises an exception that quotes the prompt, the request gives a 500 and the prompt
    appears in no log, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    response = post(QUIET_ECHO, backend=EchoingFailureBackend(), **text_body(SENTINEL))

    assert response.status_code == 500
    assert leaks() == []


def test_h2_service_variables_are_logged_by_name_only(run_cli, tmp_path, leaks):
    '''
    The value of an operator variable passed with `-v` when starting a service appears neither in the service log file,
    the CLI output, nor any log record.

    Args:
        run_cli: fixture; call it with a PDL mapping and CLI options to run the command in base/.
        tmp_path: pytest fixture; a fresh directory for this test.
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    log_path = tmp_path / 'server.log'
    result = run_cli(program_yaml(QUIET_ECHO, log_path=str(log_path)), '-v', 'api_token', SENTINEL)

    assert result.exit_code == 0, result.output
    assert SENTINEL not in log_path.read_text() and SENTINEL not in result.output
    assert leaks() == []


@pytest.mark.parametrize('form_kind', ['urlencoded', 'multipart'])
def test_h2_form_field_names_are_not_logged(leaks, form_kind):
    '''
    A form field's name is request data just as its value is: a request with a field whose name is the sentinel
    (urlencoded or multipart) succeeds, and that name appears in no log record at any level, including any listing of
    form data or context variable names, and not on stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
        form_kind: 'urlencoded' or 'multipart'.
    '''
    fields = {'document_text': 'body', SENTINEL: 'value'}
    if form_kind == 'urlencoded':
        response = post(QUIET_ECHO, data=fields)
    else:
        response = post(QUIET_ECHO, files={key: (None, value) for key, value in fields.items()})

    assert response.status_code == 200
    assert leaks() == []


def test_h2_uploaded_text_files_are_not_logged(leaks):
    '''
    For a successful upload of a non-PDF text file, neither its contents nor its filename appears in logs, stdout or
    stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    upload = (f'{SENTINEL}.txt', SENTINEL.encode(), 'text/plain')
    response = post(QUIET_ECHO, files={'document_text': upload})

    assert response.status_code == 200
    assert leaks() == []


def test_h2_a_service_request_prints_nothing(capsys):
    '''
    A successful service request writes nothing at all to stdout, even for fixed, author-written `text` blocks and model
    blocks.

    Args:
        capsys: pytest fixture; captured stdout and stderr.
    '''
    response = post('- text: author text\n' + QUIET_ECHO, **text_body('body'))

    assert response.status_code == 200
    assert capsys.readouterr().out == ''


class VerboseRecordingBackend(InMemoryBackend):
    '''Remembers the `verbose` flag of each generation: the real backend prints tokens when it is set'''

    def __init__(self):
        super().__init__(['ok'])
        self.verbose_flags = []

    def generate(self, *args, verbose=False, **kwargs):
        '''
        Record the flag, then generate as usual.

        Args:
            args, kwargs: the other backend arguments, passed through.
            verbose: the flag the service handed to the backend.
        '''
        self.verbose_flags.append(verbose)
        return super().generate(*args, verbose=verbose, **kwargs)


def test_h2_verbose_service_never_runs_the_backend_verbose():
    '''
    A service built with verbose=True calls the generation backend with verbose=False, since a real backend prints
    tokens when it is set.
    '''
    backend = VerboseRecordingBackend()
    response = post(QUIET_ECHO, backend=backend, verbose=True, **text_body('body'))

    assert response.status_code == 200
    assert backend.verbose_flags == [False]


def test_h2_model_output_in_errors_is_not_logged(leaks):
    '''
    A completion that is bound with `def:` and then causes an error quoting it (a non-boolean `until`) gives a 500, and
    the completion appears in no log, stdout or stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
    '''
    blocks = (
        '- text: go\n  contribute: [context]\n'
        '- model: some/model\n  def: answer\n  contribute: []\n'
        '- repeat: x\n  until: "${ answer }"\n'  # not a boolean, so the error quotes the completion
    )
    response = post(blocks, backend=InMemoryBackend([SENTINEL]), **text_body('body'))

    assert response.status_code == 500
    assert leaks() == []


def test_h2_rejected_paths_are_not_logged(leaks, tree):
    '''
    A request for an outside file whose name contains the sentinel is refused, and the name appears in no log, stdout or
    stderr.

    Args:
        leaks: fixture; call it to list the log and output lines that contain SENTINEL.
        tree: fixture; the (base, outside) directories, with base as the cwd.
    '''
    base, outside = tree
    (outside / f'{SENTINEL}.txt').write_text(SECRET, encoding='utf-8')
    response = post(READ, base_dir=base, data={'doc_path': f'../outside/{SENTINEL}.txt'})

    assert response.is_error
    assert leaks() == []


def logging_calls():
    '''
    Yield (location, owner, ast.Call) for every `logger.<level>(...)` or `logging.<level>(...)` call in the package,
    where location is `file:line` and owner is 'logger' or 'logging'. Used by the static logging checks.
    '''
    levels = {'debug', 'info', 'warning', 'error', 'exception', 'critical'}
    for path in sorted(SOURCE.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            if node.func.attr in levels and isinstance(owner, ast.Name) and owner.id in {'logger', 'logging'}:
                yield f'{path.relative_to(SOURCE)}:{node.lineno}', owner.id, node


def test_h2_log_messages_are_not_built_with_f_strings():
    '''
    Static check over the package source: no logging call passes an f-string as its message, so values travel as lazy
    `%` arguments that a filter can redact.
    '''
    offenders = [where for where, _, node in logging_calls() if node.args and isinstance(node.args[0], ast.JoinedStr)]

    assert offenders == []


def test_h2_library_code_does_not_log_to_the_root_logger():
    '''
    Static check over the package source: no call logs through the `logging` module itself (the root logger).
    '''
    assert [where for where, owner, _ in logging_calls() if owner == 'logging'] == []


# === H3: internals in error responses ================================================================================

class FailingBackend(InMemoryBackend):
    '''An in-memory backend whose generation fails the way a real one might, naming server-side paths'''

    def generate(self, *args, **kwargs):
        '''
        Raise an error naming INTERNAL_PATH.

        Args:
            args, kwargs: the backend arguments; unused.
        '''
        raise RuntimeError(f'could not open {INTERNAL_PATH}/weights.safetensors')


# A UUID, hyphenated or not, anywhere in a string
UUID_PATTERN = re.compile(r'[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}', re.IGNORECASE)


def assert_problem_500(response, caplog, forbidden) -> uuid.UUID:
    '''
    Assert a generic RFC 9457 500 whose incident ID is a uuid4 that also appears in an error log record; return the ID.

    Args:
        response: the httpx response of the failed request.
        caplog: pytest's log capture fixture.
        forbidden: strings (paths, values, exception text) that must not appear in the body.
    '''
    assert response.status_code == 500
    exposed = [fragment for fragment in forbidden if fragment in response.text]
    assert exposed == [], f'500 body exposes internals: {response.text}'
    assert response.headers['content-type'].startswith('application/problem+json')
    problem = json.loads(response.text)
    assert problem['status'] == 500
    match = UUID_PATTERN.search(problem['instance'])
    assert match, f'`instance` should hold a UUID: {problem}'
    incident = uuid.UUID(match.group())
    assert incident.version == 4
    assert problem['instance'] == f'urn:uuid:{incident}'  # the hyphenated form, as RFC 9562 spells a UUID URN
    assert incident_records(caplog, incident), 'the failure must be logged under the same ID'
    return incident


def incident_records(caplog, incident: uuid.UUID) -> list[str]:
    '''
    Messages of the error records that carry an incident ID.

    Args:
        caplog: pytest's log capture fixture.
        incident: the UUID taken from the response, matched in hyphenated or hex form.
    '''
    errors = (record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR)
    return [message for message in errors if str(incident) in message or incident.hex in message]


def test_h3_backend_errors_are_not_returned_to_the_client(caplog):
    '''
    A backend exception naming a server-side path gives a generic problem+json 500 (shape in assert_problem_500)
    containing no exception text or path.

    Args:
        caplog: pytest fixture; the log records emitted during the test.
    '''
    response = post(QUIET_ECHO, backend=FailingBackend(), **text_body('body'))

    assert_problem_500(response, caplog, [INTERNAL_PATH, 'weights.safetensors', 'could not open'])


def test_h3_missing_file_errors_do_not_reveal_paths(caplog, tmp_path):
    '''
    A program reading a missing file gives the generic 500, containing neither the directory nor the file name.

    Args:
        caplog: pytest fixture; the log records emitted during the test.
        tmp_path: pytest fixture; a fresh directory for this test.
    '''
    blocks = '- read: ./missing-config.txt\n  contribute: [context]\n' + QUIET_MODEL
    response = post(blocks, base_dir=tmp_path, **text_body('body'))

    assert_problem_500(response, caplog, [str(tmp_path), 'missing-config.txt'])


def test_h3_program_errors_do_not_echo_request_values(caplog):
    '''
    A program error caused by request data (a non-boolean `until`) gives the generic 500, containing neither the value
    nor the error text.

    Args:
        caplog: pytest fixture; the log records emitted during the test.
    '''
    blocks = '- repeat: x\n  until: "${ document_text }"\n'  # `until` must be a boolean; the error quotes the value
    response = post(blocks, **text_body(SENTINEL))

    assert_problem_500(response, caplog, [SENTINEL, 'must evaluate to a boolean'])


def test_h3_missing_assistant_message_is_also_a_problem_response(caplog):
    '''
    A program that runs but does not end with an assistant message gives the same generic problem+json 500, logged under
    its incident ID.

    Args:
        caplog: pytest fixture; the log records emitted during the test.
    '''
    response = post('- text: only user text\n  contribute: [context]\n', **text_body('body'))

    assert_problem_500(response, caplog, ['PDL program'])


def test_h3_the_log_names_the_exception_type_and_where_it_was_raised(caplog):
    '''
    For a backend failure, the error record carrying the response's incident ID names the exception type, the log
    includes stack frames, and the exception message appears nowhere in the log.

    Args:
        caplog: pytest fixture; the log records emitted during the test.
    '''
    response = post(QUIET_ECHO, backend=FailingBackend(), **text_body('body'))
    incident = assert_problem_500(response, caplog, [INTERNAL_PATH])

    assert any('RuntimeError' in message for message in incident_records(caplog, incident)), 'type beside the ID'
    assert 'in generate' in caplog.text  # frames
    assert INTERNAL_PATH not in caplog.text  # but not the message


class RolelessMessage(PDLBlock):
    '''Test-only block that breaks an invariant the service relies on after the program has run'''

    KEYS = TRIGGER_KEYS = frozenset({'break_messages'})

    def execute(self, context: dict, verbose: bool = False):
        '''
        Append a message with no `role` and SENTINEL as content.

        Args:
            context: the program's evaluation environment.
            verbose: unused.
        '''
        context.setdefault('_', []).append({'content': SENTINEL})


# Runs only RolelessMessage, so the failure happens after execution, when the service reads the final message
BROKEN_PROGRAM = '- break_messages: true\n'


def test_h3_unexpected_failures_are_also_problem_responses(caplog):
    '''
    A failure raised after the program has run (a final message without a `role`) gives the generic problem+json 500,
    without the message content.

    Args:
        caplog: pytest fixture; the log records emitted during the test.
    '''
    app = make_app(BROKEN_PROGRAM, extensions=[RolelessMessage])
    [response] = send(app, text_body('body'))

    assert_problem_500(response, caplog, [SENTINEL])


def test_h3_unexpected_failures_do_not_escape_to_the_server():
    '''
    For that same failure, no exception propagates out of the application to the server, which would log it with its
    message; the client gets a 500. An exception handler that responds and then re-raises does not satisfy this.
    '''
    app = make_app(BROKEN_PROGRAM, extensions=[RolelessMessage])
    [response] = send(app, text_body('body'), propagate=True)

    assert response.status_code == 500


def test_h3_program_failures_do_not_escape_to_the_server_control():
    '''
    Control: a failure during program execution produces a 500 and no exception propagates out of the application.
    '''
    [response] = send(make_app(QUIET_ECHO, FailingBackend()), text_body('body'), propagate=True)

    assert response.status_code == 500


def test_h3_each_failure_gets_its_own_id(caplog):
    '''
    Two failing requests to one application each get a conforming problem response, with different incident IDs.

    Args:
        caplog: pytest fixture; the log records emitted during the test.
    '''
    app = make_app(QUIET_ECHO, FailingBackend())

    async def go():
        async with client_for(app) as client:
            return [await client.post('/gen', **text_body('body')) for _ in range(2)]

    first, second = (assert_problem_500(response, caplog, []) for response in asyncio.run(go()))
    assert first != second


def test_h3_framework_debug_mode_is_off_control():
    '''
    Control: FastAPI debug mode, which returns tracebacks to clients, is off even for a service built with verbose=True.
    '''
    assert make_app(FIXED_ANSWER, verbose=True).debug is False
