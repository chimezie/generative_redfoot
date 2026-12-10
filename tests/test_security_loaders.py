'''
Security tests for the places where loading something can execute code or pull in more than intended.

Only the operator and the program author may choose modules, models, templates or files; request data fills declared
slots (docs/security_hardening.md). The conditions covered are the expression sandbox (no escapes, no mutation of
context values), minimum versions of security-relevant dependencies, safe YAML loading, who chooses the model and
whether its code is trusted, and WordLoom inclusions (confined to the loom's directory and bounded in total size).

Test names ending in `_control` check behaviour that restrictions must not break, or a protection that must be kept.

Run one test, or one parameter of it, with:

    uv run --no-sync pytest 'tests/test_security_loaders.py::test_expressions_cannot_mutate_context_values[list]' --tb=short

or select a group with `-k`, for example `-k loom`.
'''

import ast
import re
import tomllib
from pathlib import Path

import pytest
import security_contract as names
from security_helpers import FIXED_ANSWER, QUIET_ECHO, post, text_body

from generative_redfoot import cli, prompts
from generative_redfoot.expressions import evaluate
from generative_redfoot.generation import GenerationDefaults, InMemoryBackend

ROOT = Path(__file__).parent.parent  # repository root, for pyproject.toml and the sources


def version_floor(package: str) -> tuple[int, ...]:
    '''
    The `>=` version pyproject.toml requires for a dependency as a tuple, or () when there is none.

    Args:
        package: distribution name, matched case-insensitively.
    '''
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    for requirement in project['dependencies']:
        if re.match(rf'{package}(?![\w-])', requirement, re.IGNORECASE):
            match = re.search(r'>=\s*([\d.]+)', requirement)
            return tuple(int(part) for part in match.group(1).split('.')) if match else ()
    return ()


@pytest.mark.parametrize(('package', 'minimum'), [('jinja2', (3, 1, 6)), ('starlette', (1, 3, 1))])
def test_patched_dependency_versions_are_required(package, minimum):
    '''
    pyproject.toml declares a minimum version for jinja2 and for starlette that excludes releases affected by
    CVE-2025-27516 (sandbox escape) and CVE-2026-54283 (form-parsing denial of service).

    Args:
        package: dependency name in pyproject.toml.
        minimum: lowest acceptable version floor, as a tuple.
    '''
    assert version_floor(package) >= minimum


@pytest.mark.parametrize(
    'expression',
    [
        "${ ''.__class__.__mro__ }",
        '${ evaluate.__globals__ }',
        "${ '{0.__class__}'.format(value) }",
        "${ (''|attr('__class__')).__mro__ }",
    ],
)
def test_expression_sandbox_blocks_known_escapes_control(expression):
    '''
    Control: expressions that try to escape the Jinja sandbox raise an evaluation error.

    Args:
        expression: a known sandbox escape.
    '''
    with pytest.raises(ValueError, match='Error evaluating expression'):
        result = evaluate(expression, {'value': 'x'})
        str(result)  # an unsafe attribute may only fail once used


@pytest.mark.parametrize(
    ('expression', 'value'),
    [
        pytest.param('${ value.append(1) }', [], id='list'),
        pytest.param("${ value.update({'a': 1}) }", {}, id='dict'),
    ],
)
def test_expressions_cannot_mutate_context_values(expression, value):
    '''
    Expressions may read context values but not change them: calling a mutating method on a list or dict raises an
    evaluation error and leaves the value as it was.

    Args:
        expression: expression calling a mutating method on `value`.
        value: the container it tries to change.
    '''
    original = type(value)(value)
    with pytest.raises(ValueError, match='Error evaluating expression'):
        evaluate(expression, {'value': value})

    assert value == original


def test_remote_model_code_is_not_trusted_by_default_control():
    '''
    Control: running code shipped in a model repository is off by default, both in the CLI option and in the library
    defaults.
    '''
    option = next(param for param in cli.main.params if param.name == 'trust_remote_code')

    assert option.default is False and GenerationDefaults().trust_remote_code is False


def test_request_text_is_never_evaluated_as_a_template_control():
    '''
    Control: `${ ... }` in a request body reaches the model as literal text.
    '''
    backend = InMemoryBackend(['ok'])
    response = post(QUIET_ECHO, backend=backend, **text_body('${ 6 * 7 }'))

    assert response.status_code == 200
    assert b'${ 6 * 7 }' in bytes(backend.calls[0]['tokens'])


def test_a_request_cannot_choose_the_model_control():
    '''
    Control: a form field named `model` does not change which model is loaded.
    '''
    backend = InMemoryBackend(['ok'])
    response = post(QUIET_ECHO, backend=backend, data={'document_text': 'body', 'model': 'attacker/model'})

    assert response.status_code == 200
    assert [path for path, _ in backend.loads] == ['some/model']


def test_yaml_is_only_loaded_safely_control():
    '''
    Static check (control): no source file uses a YAML loader able to construct arbitrary objects.
    '''
    offenders = [
        f'{path.name}:{node.lineno}'
        for path in sorted((ROOT / 'src').rglob('*.py'))
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == 'yaml'
        and node.attr in {'load', 'load_all', 'full_load', 'unsafe_load', 'Loader', 'UnsafeLoader', 'FullLoader'}
    ]

    assert offenders == []


def loom_including(directory: Path, reference: str) -> Path:
    '''
    Write a loom whose `item` pulls in other files, and return its path.

    Args:
        directory: where to create `p.loom.toml`.
        reference: inclusion string, e.g. `file:x.md` or `dir:parts`.
    '''
    loom = directory / 'p.loom.toml'
    loom.write_text(f'lang = "en"\n\n[item]\n_ = "{{body}}"\n_m = ["body"]\nbody = "{reference}"\n', encoding='utf-8')
    return loom


@pytest.mark.parametrize('reference', ['file:link.md', 'file:dirlink/secret.md'])
def test_loom_inclusion_cannot_follow_symlinks_out_control(tmp_path, reference):
    '''
    Control: a loom inclusion that leaves the loom's directory through a symlinked file or directory is refused.

    Args:
        tmp_path: pytest fixture; a fresh directory for this test.
        reference: inclusion naming a symlink.
    '''
    inside, outside = tmp_path / 'prompts', tmp_path / 'outside'
    inside.mkdir()
    outside.mkdir()
    (outside / 'secret.md').write_text('SECRET', encoding='utf-8')
    (inside / 'link.md').symlink_to(outside / 'secret.md')
    (inside / 'dirlink').symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match='escapes'):
        prompts.load(loom_including(inside, reference), 'item')


def test_loom_inclusion_total_size_is_capped(tmp_path):
    '''
    The text one loom load includes is bounded in total: files each under the per-file limit, adding up to
    DEFAULT_INCLUDED_BYTES_BELOW, are refused.

    Args:
        tmp_path: pytest fixture; a fresh directory for this test.
    '''
    parts = tmp_path / 'parts'
    parts.mkdir()
    size = 1536 * 1024  # under WordLoom's per-file limit, so only a total cap can refuse the lot
    for number in range(names.DEFAULT_INCLUDED_BYTES_BELOW // size):
        (parts / f'{number:02}.txt').write_text('x' * size, encoding='utf-8')

    with pytest.raises(ValueError):  # noqa: PT011 (any message)
        prompts.load(loom_including(tmp_path, 'dir:parts'), 'item')


def test_programs_without_inclusions_are_unaffected_control():
    '''
    Control: a program with no loom inclusions runs normally.
    '''
    assert post(FIXED_ANSWER, **text_body('body')).status_code == 200
